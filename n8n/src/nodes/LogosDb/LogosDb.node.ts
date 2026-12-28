import type {
  IDataObject,
  IExecuteFunctions,
  INodeExecutionData,
  INodeType,
  INodeTypeDescription,
} from 'n8n-workflow';
import { NodeOperationError } from 'n8n-workflow';

// Native addon: CommonJS only, no ESM alternative
// eslint-disable-next-line @typescript-eslint/no-require-imports
const { DB, DIST_COSINE } = require('logosdb') as {
  DB: new (p: string, opts?: { dim?: number; maxElements?: number; distance?: number }) => LogosDB;
  DIST_COSINE: number;
};

interface SearchHit {
  id: number;
  score: number;
  text: string | null;
  timestamp: string | null;
}

interface Payload {
  label: number;
  y: number;
  tagBits: bigint;
  flags: number;
}

interface PayloadFilter {
  topK: number;
  label?: number;
  tagBitsAll?: bigint;
  tagBitsAny?: bigint;
  tagBitsNone?: bigint;
}

interface LogosDB {
  replace(id: number, embedding: number[], text?: string, timestamp?: string): void;
  upsertByKey(key: string, embedding: number[], text?: string, timestamp?: string): number;
  getIdByKey(key: string): number | null;
  getByKey(key: string): {
    id: number;
    embedding: Float32Array | number[];
    text: string | null;
    timestamp: string | null;
  };
  deleteByKey(key: string): void;
  setPayload(
    id: number,
    payload: { label: number; y: number; tagBits: bigint; flags: number },
  ): void;
  getPayload(id: number): Payload | null;
  searchPayload(queryEmbedding: number[], options: PayloadFilter): SearchHit[];
  put(embedding: number[], text?: string, timestamp?: string): number;
  search(queryEmbedding: number[], topK?: number): SearchHit[];
  delete(id: number): void;
  count(): number;
  countLive(): number;
  dim(): number;
  close(): void;
}

// In-process registry: dbPath → DB instance
const _registry = new Map<string, LogosDB>();

function openDb(dbPath: string, dim: number): LogosDB {
  const key = dbPath;
  if (_registry.has(key)) return _registry.get(key)!;
  const db = new DB(dbPath, { dim, distance: DIST_COSINE });
  _registry.set(key, db);
  return db;
}

function integer(value: unknown, name: string, max: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value > max) {
    throw new Error('"' + name + '" must be an integer between 0 and ' + max);
  }
  return value;
}

function bits(value: unknown, name: string): bigint {
  const str = typeof value === 'number' && Number.isSafeInteger(value) ? String(value) : value;
  if (typeof str !== 'string' || !/^(?:[0-9]+|0[xX][0-9a-fA-F]+)$/.test(str)) {
    throw new Error('"' + name + '" must be an unsigned 64-bit integer in decimal or hexadecimal');
  }
  const result = BigInt(str);
  if (result > 0xffffffffffffffffn) {
    throw new Error('"' + name + '" must be an unsigned 64-bit integer');
  }
  return result;
}

function payloadJson(payload: Payload | null): IDataObject | null {
  if (payload === null) return null;
  return {
    label: payload.label,
    y: payload.y,
    tagBits: payload.tagBits.toString(),
    flags: payload.flags,
  };
}

async function embed(texts: string[], provider: string, apiKey: string): Promise<number[][]> {
  if (provider === 'openai') {
    const res = await fetch('https://api.openai.com/v1/embeddings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify({ input: texts, model: 'text-embedding-3-small' }),
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => '');
      throw new Error(
        `OpenAI embed error ${res.status}${detail ? `: ${detail.slice(0, 240)}` : ''}`,
      );
    }
    const data = (await res.json()) as { data: Array<{ index: number; embedding: number[] }> };
    return data.data.sort((a, b) => a.index - b.index).map((d) => d.embedding);
  }

  if (provider === 'voyage') {
    const res = await fetch('https://api.voyageai.com/v1/embeddings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify({ input: texts, model: 'voyage-3' }),
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => '');
      throw new Error(
        `Voyage embed error ${res.status}${detail ? `: ${detail.slice(0, 240)}` : ''}`,
      );
    }
    const data = (await res.json()) as { data: Array<{ embedding: number[] }> };
    return data.data.map((d) => d.embedding);
  }

  throw new Error(`Unknown embedding provider: ${provider}`);
}

export class LogosDb implements INodeType {
  description: INodeTypeDescription = {
    displayName: 'LogosDB',
    name: 'logosDb',
    icon: 'file:logosdb.svg',
    group: ['transform'],
    version: 1,
    subtitle: '={{$parameter["operation"]}}',
    description: 'Semantic vector database: store and search embeddings locally',
    defaults: { name: 'LogosDB' },
    inputs: ['main'],
    outputs: ['main'],
    credentials: [{ name: 'logosDbApi', required: true }],
    properties: [
      {
        displayName: 'Operation',
        name: 'operation',
        type: 'options',
        noDataExpression: true,
        options: [
          {
            name: 'Insert',
            value: 'insert',
            description: 'Embed text and insert into the database',
            action: 'Insert a text into the database',
          },
          {
            name: 'Search',
            value: 'search',
            description: 'Search for semantically similar texts',
            action: 'Search for similar texts',
          },
          {
            name: 'Delete',
            value: 'delete',
            description: 'Delete an entry by row ID',
            action: 'Delete an entry by row ID',
          },
          {
            name: 'Info',
            value: 'info',
            description: 'Get database statistics',
            action: 'Get database statistics',
          },
          {
            name: 'Replace',
            value: 'replace',
            description: 'Replace an existing entry in place, keeping its row ID',
            action: 'Replace an existing entry in place, keeping its row ID',
          },
          {
            name: 'Upsert by Key (Experimental)',
            value: 'upsertByKey',
            description: 'Insert or update an entry identified by an external string key',
            action: 'Insert or update an entry identified by an external string key',
          },
          {
            name: 'Get by Key (Experimental)',
            value: 'getByKey',
            description: 'Get an entry by its external string key',
            action: 'Get an entry by its external string key',
          },
          {
            name: 'Delete by Key (Experimental)',
            value: 'deleteByKey',
            description: 'Delete an entry by its external string key',
            action: 'Delete an entry by its external string key',
          },
          {
            name: 'Set Payload (Experimental)',
            value: 'setPayload',
            description: 'Set the payload of an existing entry',
            action: 'Set the payload of an existing entry',
          },
          {
            name: 'Get Payload (Experimental)',
            value: 'getPayload',
            description: 'Get the payload of an existing entry',
            action: 'Get the payload of an existing entry',
          },
        ],
        default: 'search',
      },

      // ── Insert ───────────────────────────────────────────────────────────
      {
        displayName: 'Text',
        name: 'text',
        type: 'string',
        typeOptions: { rows: 3 },
        default: '',
        required: true,
        displayOptions: { show: { operation: ['insert'] } },
        description: 'Text to embed and store',
      },
      {
        displayName: 'Timestamp',
        name: 'timestamp',
        type: 'string',
        default: '',
        displayOptions: { show: { operation: ['insert'] } },
        description: 'Optional ISO 8601 timestamp',
      },
      {
        displayName: 'Vector Dimension',
        name: 'dim',
        type: 'number',
        default: 1536,
        displayOptions: { show: { operation: ['insert'] } },
        description: 'Embedding dimension: must match the model (1536 for OpenAI, 1024 for Voyage)',
      },

      // ── Search ───────────────────────────────────────────────────────────
      {
        displayName: 'Query',
        name: 'query',
        type: 'string',
        default: '',
        required: true,
        displayOptions: { show: { operation: ['search'] } },
        description: 'Natural-language search query',
      },
      {
        displayName: 'Top K',
        name: 'topK',
        type: 'number',
        default: 5,
        displayOptions: { show: { operation: ['search'] } },
      },
      {
        displayName: 'Vector Dimension',
        name: 'dim',
        type: 'number',
        default: 1536,
        displayOptions: { show: { operation: ['search'] } },
      },

      // ── Delete ───────────────────────────────────────────────────────────
      {
        displayName: 'Row ID',
        name: 'rowId',
        type: 'number',
        default: 0,
        required: true,
        displayOptions: { show: { operation: ['delete'] } },
      },
      {
        displayName: 'Vector Dimension',
        name: 'dim',
        type: 'number',
        default: 1536,
        displayOptions: { show: { operation: ['delete'] } },
      },
      {
        displayName: 'Row ID',
        name: 'rowId',
        type: 'number',
        default: 0,
        required: true,
        displayOptions: {
          show: {
            operation: ['replace'],
          },
        },
      },
      {
        displayName: 'Identify By',
        name: 'payloadTarget',
        type: 'options',
        default: 'id',
        options: [
          {
            name: 'Row ID',
            value: 'id',
          },
          {
            name: 'External Key',
            value: 'key',
          },
        ],
        displayOptions: {
          show: {
            operation: ['setPayload', 'getPayload'],
          },
        },
      },
      {
        displayName: 'Row ID',
        name: 'rowId',
        type: 'number',
        default: 0,
        required: true,
        displayOptions: {
          show: {
            operation: ['setPayload', 'getPayload'],
            payloadTarget: ['id'],
          },
        },
      },
      {
        displayName: 'External Key',
        name: 'externalKey',
        type: 'string',
        default: '',
        required: true,
        description: 'External key, up to 1024 UTF-8 bytes',
        displayOptions: {
          show: {
            operation: ['upsertByKey', 'getByKey', 'deleteByKey'],
          },
        },
      },
      {
        displayName: 'External Key',
        name: 'externalKey',
        type: 'string',
        default: '',
        required: true,
        description: 'External key, up to 1024 UTF-8 bytes',
        displayOptions: {
          show: {
            operation: ['setPayload', 'getPayload'],
            payloadTarget: ['key'],
          },
        },
      },
      {
        displayName: 'Text',
        name: 'text',
        type: 'string',
        typeOptions: {
          rows: 3,
        },
        default: '',
        required: true,
        description: 'Text to embed and store',
        displayOptions: {
          show: {
            operation: ['replace', 'upsertByKey'],
          },
        },
      },
      {
        displayName: 'Timestamp',
        name: 'timestamp',
        type: 'string',
        default: '',
        description: 'Optional ISO 8601 timestamp; defaults to the current time',
        displayOptions: {
          show: {
            operation: ['replace', 'upsertByKey'],
          },
        },
      },
      {
        displayName: 'Vector Dimension',
        name: 'dim',
        type: 'number',
        default: 1536,
        displayOptions: {
          show: {
            operation: [
              'replace',
              'upsertByKey',
              'getByKey',
              'deleteByKey',
              'setPayload',
              'getPayload',
            ],
          },
        },
      },
      {
        displayName: 'Label',
        name: 'payloadLabel',
        type: 'number',
        default: 0,
        description: 'Unsigned 32-bit label used for filtering',
        displayOptions: {
          show: {
            operation: ['setPayload'],
          },
        },
      },
      {
        displayName: 'Numeric Value',
        name: 'payloadY',
        type: 'number',
        default: 0,
        description: 'Numeric value stored with the payload',
        displayOptions: {
          show: {
            operation: ['setPayload'],
          },
        },
      },
      {
        displayName: 'Tag Bits',
        name: 'payloadTagBits',
        type: 'string',
        default: '0',
        description: 'Unsigned 64-bit mask, decimal or hexadecimal (for example 0x3)',
        displayOptions: {
          show: {
            operation: ['setPayload'],
          },
        },
      },
      {
        displayName: 'Flags',
        name: 'payloadFlags',
        type: 'number',
        default: 0,
        description: 'Flags from 0 to 255; the presence flag (1) is always set',
        displayOptions: {
          show: {
            operation: ['setPayload'],
          },
        },
      },
      {
        displayName: 'Payload Filters (Experimental)',
        name: 'payloadFilters',
        type: 'collection',
        placeholder: 'Add Filter',
        default: {},
        displayOptions: {
          show: {
            operation: ['search'],
          },
        },
        options: [
          {
            displayName: 'Label',
            name: 'label',
            type: 'number',
            default: 0,
            description: 'Only return entries with this payload label',
          },
          {
            displayName: 'Tag Bits: All',
            name: 'tagBitsAll',
            type: 'string',
            default: '0',
            description: 'Only return entries with all of these tag bits (decimal or hexadecimal)',
          },
          {
            displayName: 'Tag Bits: Any',
            name: 'tagBitsAny',
            type: 'string',
            default: '0',
            description:
              'Only return entries with at least one of these tag bits (decimal or hexadecimal)',
          },
          {
            displayName: 'Tag Bits: None',
            name: 'tagBitsNone',
            type: 'string',
            default: '0',
            description: 'Only return entries with none of these tag bits (decimal or hexadecimal)',
          },
        ],
      },
    ],
  };

  async execute(this: IExecuteFunctions): Promise<INodeExecutionData[][]> {
    const items = this.getInputData();
    const results: INodeExecutionData[] = [];

    const creds = await this.getCredentials('logosDbApi');
    const dbPath = String(creds.dbPath);
    const embeddingProvider = String(creds.embeddingProvider);
    const apiKey =
      embeddingProvider === 'openai'
        ? String(creds.openAiApiKey)
        : String(creds.voyageApiKey ?? '');

    const operation = this.getNodeParameter('operation', 0) as string;

    for (let i = 0; i < items.length; i++) {
      try {
        if (operation === 'insert') {
          const text = this.getNodeParameter('text', i) as string;
          const timestamp = this.getNodeParameter('timestamp', i) as string;
          const dim = this.getNodeParameter('dim', i) as number;

          if (!text)
            throw new NodeOperationError(this.getNode(), '"text" is required', { itemIndex: i });
          if (embeddingProvider === 'none') {
            throw new NodeOperationError(
              this.getNode(),
              'Embedding provider is set to "none". Provide a vector manually via the "Insert Vector" operation.',
              { itemIndex: i },
            );
          }

          const [vec] = await embed([text], embeddingProvider, apiKey);
          const db = openDb(dbPath, vec.length || dim);
          const id = db.put(vec, text, timestamp || new Date().toISOString());
          results.push({ json: { id, text, dim: vec.length } });
        } else if (operation === 'search') {
          const query = this.getNodeParameter('query', i) as string;
          const topK = this.getNodeParameter('topK', i) as number;
          const dim = this.getNodeParameter('dim', i) as number;

          if (!query)
            throw new NodeOperationError(this.getNode(), '"query" is required', { itemIndex: i });

          const filters = this.getNodeParameter('payloadFilters', i, {}) as IDataObject;
          const payloadFilter: PayloadFilter = { topK };
          if (filters.label !== undefined) {
            payloadFilter.label = integer(filters.label, 'label', 0xffffffff);
          }
          for (const name of ['tagBitsAll', 'tagBitsAny', 'tagBitsNone'] as const) {
            if (filters[name] !== undefined) payloadFilter[name] = bits(filters[name], name);
          }
          const [vec] = await embed([query], embeddingProvider, apiKey);
          const db = openDb(dbPath, vec.length || dim);
          const hits =
            Object.keys(filters).length > 0
              ? db.searchPayload(vec, payloadFilter)
              : db.search(vec, topK);
          results.push({
            json: {
              results: hits.map((h) => ({
                id: h.id,
                score: Math.round(h.score * 10000) / 10000,
                text: h.text,
                timestamp: h.timestamp,
              })),
              query,
              count: hits.length,
            },
          });
        } else if (operation === 'delete') {
          const rowId = this.getNodeParameter('rowId', i) as number;
          const dim = this.getNodeParameter('dim', i) as number;
          const db = openDb(dbPath, dim);
          db.delete(rowId);
          results.push({ json: { deleted: true, id: rowId } });
        } else if (
          [
            'replace',
            'upsertByKey',
            'getByKey',
            'deleteByKey',
            'setPayload',
            'getPayload',
          ].includes(operation)
        ) {
          const dim = this.getNodeParameter('dim', i) as number;
          let key: string | undefined;
          let rowId = 0;
          const byKey =
            ['upsertByKey', 'getByKey', 'deleteByKey'].includes(operation) ||
            (['setPayload', 'getPayload'].includes(operation) &&
              this.getNodeParameter('payloadTarget', i, 'id') === 'key');
          if (byKey) {
            const value = this.getNodeParameter('externalKey', i);
            if (
              typeof value !== 'string' ||
              value.length === 0 ||
              Buffer.byteLength(value, 'utf8') > 1024 ||
              value.includes('\0')
            ) {
              throw new Error(
                '"externalKey" must be a non-empty string of up to 1024 UTF-8 bytes without NUL characters',
              );
            }
            key = value;
          } else {
            rowId = integer(this.getNodeParameter('rowId', i), 'rowId', Number.MAX_SAFE_INTEGER);
          }

          if (operation === 'replace' || operation === 'upsertByKey') {
            const text = this.getNodeParameter('text', i) as string;
            const timestamp = this.getNodeParameter('timestamp', i) as string;
            if (typeof text !== 'string' || !text) throw new Error('"text" is required');
            if (embeddingProvider === 'none') {
              throw new Error(
                'Embedding provider is set to "none". Select OpenAI or Voyage AI to embed text.',
              );
            }
            const [vec] = await embed([text], embeddingProvider, apiKey);
            if (!vec || vec.length === 0) throw new Error('Embedding provider returned no vector');
            const db = openDb(dbPath, vec.length || dim);
            const ts = timestamp || new Date().toISOString();
            if (operation === 'replace') {
              db.replace(rowId, vec, text, ts);
              results.push({ json: { id: rowId, text, dim: vec.length }, pairedItem: i });
            } else {
              const id = db.upsertByKey(key!, vec, text, ts);
              results.push({
                json: { id, key: key!, text, dim: vec.length },
                pairedItem: i,
              });
            }
          } else {
            const db = openDb(dbPath, dim);
            if (operation === 'getByKey') {
              if (db.getIdByKey(key!) === null) {
                results.push({ json: { found: false, key: key! }, pairedItem: i });
              } else {
                const row = db.getByKey(key!);
                results.push({
                  json: {
                    found: true,
                    id: row.id,
                    key: key!,
                    text: row.text,
                    timestamp: row.timestamp,
                    embedding: Array.from(row.embedding),
                  },
                  pairedItem: i,
                });
              }
            } else if (operation === 'deleteByKey') {
              const id = db.getIdByKey(key!);
              if (id === null) {
                results.push({ json: { deleted: false, key: key! }, pairedItem: i });
              } else {
                db.deleteByKey(key!);
                results.push({ json: { deleted: true, id, key: key! }, pairedItem: i });
              }
            } else {
              let id = rowId;
              if (key !== undefined) {
                const resolved = db.getIdByKey(key);
                if (resolved === null) throw new Error('External key not found: ' + key);
                id = resolved;
              }
              if (operation === 'setPayload') {
                const y = this.getNodeParameter('payloadY', i, 0) as number;
                if (
                  typeof y !== 'number' ||
                  !Number.isFinite(y) ||
                  !Number.isFinite(Math.fround(y))
                ) {
                  throw new Error('"payloadY" must be a finite 32-bit floating-point number');
                }
                db.setPayload(id, {
                  label: integer(
                    this.getNodeParameter('payloadLabel', i, 0),
                    'payloadLabel',
                    0xffffffff,
                  ),
                  y,
                  tagBits: bits(this.getNodeParameter('payloadTagBits', i, '0'), 'payloadTagBits'),
                  flags: integer(this.getNodeParameter('payloadFlags', i, 0), 'payloadFlags', 255),
                });
              }
              const output: IDataObject = { id, payload: payloadJson(db.getPayload(id)) };
              if (key !== undefined) output.key = key;
              results.push({ json: output, pairedItem: i });
            }
          }
        } else if (operation === 'info') {
          // Info works without embedding: open with placeholder dim
          const db = openDb(dbPath, 1536);
          results.push({
            json: {
              count: db.count(),
              countLive: db.countLive(),
              dim: db.dim(),
              path: dbPath,
            },
          });
        } else {
          throw new Error('Unknown operation: ' + operation);
        }
      } catch (err) {
        if (this.continueOnFail()) {
          results.push({ json: { error: (err as Error).message }, pairedItem: i });
        } else {
          throw err;
        }
      }
    }

    return [results];
  }
}
