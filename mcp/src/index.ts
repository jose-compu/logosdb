#!/usr/bin/env node
/**
 * logosdb-mcp-server — MCP server exposing LogosDB to Claude Code and other MCP clients.
 *
 * Environment variables:
 *   LOGOSDB_PATH          Base directory for all namespaces  (default: ./.logosdb)
 *   EMBEDDING_PROVIDER    Default: local Transformers.js (see below). Opt-in cloud: openai | voyage.
 *                           Local aliases: transformers | local | auto (same as default).
 *                           Local HTTP: ollama
 *   TRANSFORMERS_MODEL    HF id for Transformers.js (default: Xenova/all-MiniLM-L6-v2)
 *   TRANSFORMERS_EMBEDDING_DIM / EMBEDDING_DIM — vector size (default 384 for MiniLM)
 *   OLLAMA_HOST           Base URL when EMBEDDING_PROVIDER=ollama (default http://127.0.0.1:11434)
 *   OLLAMA_EMBED_MODEL    Ollama embedding model (default nomic-embed-text)
 *   OLLAMA_EMBEDDING_DIM  Default 768 for nomic — must match actual model output
 *   OPENAI_API_KEY        Required when EMBEDDING_PROVIDER=openai
 *   VOYAGE_API_KEY        Required when EMBEDDING_PROVIDER=voyage
 *   LOGOSDB_CHUNK_SIZE             Target characters per chunk for file indexing (default: 800)
 *   LOGOSDB_CHUNK_CONTEXT          Situating prefix on embeds: off | header | llm (default header)
 *   LOGOSDB_QUOTA_MAX_VECTORS      Max live vectors per namespace, 0 = unlimited (default 0)
 *   LOGOSDB_QUOTA_MAX_NAMESPACES   Max namespaces under LOGOSDB_PATH, 0 = unlimited (default 0)
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
  type Tool,
} from '@modelcontextprotocol/sdk/types.js';
import * as fs from 'fs';
import * as path from 'path';

import { resolveConfig, embed, embedBatch, type EmbeddingConfig } from './embeddings.js';
import { NamespaceStore, type ProducerTag } from './store.js';
import { putVectors, queryVectors } from './neuralese.js';
import { chunk, resolveChunkMode, type ChunkMode } from './chunker.js';
import {
  embedTextForChunk,
  resolveChunkContextMode,
  type ChunkContextMode,
} from './chunk-context.js';
import {
  clampChunkSize,
  clampTopK,
  clientWorkspaceRoots,
  collectFilesSafe,
  readFileBoundedUtf8,
  resolveIndexablePath,
  validateMetadata,
  validateUserText,
} from './security.js';
import { respectGitignoreDefault } from './gitignore-walker.js';
import {
  loadManifest,
  MANIFEST_VERSION,
  manifestPath,
  pruneRemovedPaths,
  saveManifest,
  type FileIndexManifest,
} from './file-index-manifest.js';
import { hybridRerank, type FusionStrategy } from './hybrid.js';
import {
  serializeTags,
  parseTags,
  matchesFilter,
  validateTags,
  validateFilter,
  type Tags,
  type FilterPredicate,
} from './metadata-filter.js';
import { loadQuotaConfig, checkVectorQuota, checkNsQuota } from './quota.js';
import { MAX_CANDIDATE_K, MAX_FILTER_K, parseCandidateK, parseEfSearch } from './search-limits.js';
import { applyCli, readPackageVersion } from './cli.js';

const cliMode = applyCli(process.argv.slice(2));
if (cliMode !== 'server') {
  process.exit(0);
}

const PACKAGE_VERSION = readPackageVersion();

// ── Configuration ─────────────────────────────────────────────────────────────

const LOGOSDB_PATH = process.env.LOGOSDB_PATH ?? path.join(process.cwd(), '.logosdb');

function parseProducerTag(raw: unknown): ProducerTag {
  if (raw == null || typeof raw !== 'object') throw new Error('"producer" is required');
  const o = raw as Record<string, unknown>;
  const modelId = String(o.modelId ?? '');
  const point = String(o.point ?? '');
  const dim = typeof o.dim === 'number' ? o.dim : parseInt(String(o.dim), 10);
  const dtypeRaw = String(o.dtype ?? '');
  if (!modelId || !point || !Number.isFinite(dim) || dim <= 0) {
    throw new Error('producer requires modelId, point, and dim');
  }
  if (dtypeRaw !== 'float32' && dtypeRaw !== 'float16') {
    throw new Error('producer.dtype must be float32 or float16');
  }
  return { modelId, point, dim, dtype: dtypeRaw };
}
const CHUNK_SIZE = clampChunkSize(parseInt(process.env.LOGOSDB_CHUNK_SIZE ?? '800', 10), 800);

/** Global default chunk mode; overridable per-call via the `chunking` parameter. */
const CHUNK_MODE_DEFAULT: ChunkMode = (() => {
  const raw = (process.env.LOGOSDB_CHUNK_MODE ?? 'auto').trim().toLowerCase();
  if (raw === 'line' || raw === 'section' || raw === 'legacy') return raw as ChunkMode;
  return 'auto';
})();

/** Global default situating-context mode; overridable per-call via `chunk_context`. */
const CHUNK_CONTEXT_DEFAULT: ChunkContextMode = resolveChunkContextMode();

let embCfg: EmbeddingConfig;
try {
  embCfg = resolveConfig();
} catch (err) {
  process.stderr.write(`[logosdb-mcp] WARNING: ${(err as Error).message}\n`);
  // Allow server to start so list/info tools still work; embed calls will throw at call time.
  embCfg = {
    provider: 'transformers',
    dim: 384,
    model: process.env.TRANSFORMERS_MODEL ?? 'Xenova/all-MiniLM-L6-v2',
  };
}

const store = new NamespaceStore(LOGOSDB_PATH);
const quotaCfg = loadQuotaConfig();

// ── Tool definitions ───────────────────────────────────────────────────────────

const TOOLS: Tool[] = [
  {
    name: 'logosdb_index',
    description:
      'Store a piece of text in a LogosDB namespace for later semantic retrieval. ' +
      'Use this to persist knowledge, code snippets, notes, or any textual context across sessions. ' +
      'Optional `tags` attach structured key/value metadata (strings, numbers, booleans) that can be ' +
      'filtered at search time using the `filter` parameter of logosdb_search.',
    inputSchema: {
      type: 'object',
      properties: {
        text: { type: 'string', description: 'Text to index' },
        namespace: {
          type: 'string',
          description: 'Collection name (e.g. "code", "notes", "docs")',
        },
        metadata: {
          type: 'string',
          description: 'Optional extra label stored alongside the text (legacy flat string)',
        },
        tags: {
          type: 'object',
          description:
            'Optional structured metadata: key/value pairs where values are strings, numbers, or booleans. ' +
            'Searchable via the `filter` predicate in logosdb_search. ' +
            'Example: {"lang":"typescript","priority":2,"reviewed":true}',
          additionalProperties: { type: ['string', 'number', 'boolean'] },
        },
      },
      required: ['text', 'namespace'],
    },
  },
  {
    name: 'logosdb_index_file',
    description:
      'Read a file OR directory from disk, chunk each file, embed the chunks, and store them in a namespace. ' +
      'When given a directory it walks recursively, skipping hidden paths and node_modules. ' +
      'When a Git working tree is detected the walker honours `.gitignore` (root + nested + `.git/info/exclude` + global excludes); disable with `respect_gitignore=false` or `LOGOSDB_RESPECT_GITIGNORE=0`. ' +
      'Supports any UTF-8 text file (source code, markdown, plain text). ' +
      'With incremental=true, skips files unchanged since last index (mtime+size+chunk_size+chunking), re-indexes modified files after deleting their previous chunk rows, and when indexing a directory removes DB rows for files that disappeared from disk. ' +
      'Chunking defaults to "auto": code splits on function/class boundaries (large units then use a ~50-line window with overlap), markdown/rst splits on headings, other text splits on paragraphs and sentence boundaries. Each stored row is labeled with the file path and line range. Override with `chunking`.',
    inputSchema: {
      type: 'object',
      properties: {
        path: {
          type: 'string',
          description: 'Absolute or relative path to a file or directory',
        },
        namespace: { type: 'string', description: 'Collection name' },
        chunk_size: {
          type: 'number',
          description: `Target characters per chunk for "legacy" and "section" modes (default: ${CHUNK_SIZE}). Ignored in "line" mode.`,
        },
        chunking: {
          type: 'string',
          enum: ['auto', 'line', 'section', 'legacy'],
          description:
            'Chunking strategy. "auto" (default) picks per file type: code → function/class boundaries, then a ~50-line window with overlap inside a large unit; .md/.rst → heading sections; everything else → paragraphs, with sentence boundaries inside a long paragraph. ' +
            '"line": force the code strategy. "section": force heading splits. "legacy": paragraph/character merge. ' +
            'Pass "auto" to force this selection. Omit the field to use LOGOSDB_CHUNK_MODE (default auto).',
        },
        incremental: {
          type: 'boolean',
          description:
            'If true, only index new or changed files (vs last run in this namespace); delete old chunks for changed or removed files. Default false (full re-chunk of every file, may duplicate rows).',
        },
        respect_gitignore: {
          type: 'boolean',
          description:
            'Skip files matched by `.gitignore` rules of the enclosing Git working tree (root + nested + `.git/info/exclude` + global excludes). Default: true when `.git` is detected, else no-op. Set false to fall back to the legacy SKIP_DIRS + extension filters only. Env override: `LOGOSDB_RESPECT_GITIGNORE=0`.',
        },
        tags: {
          type: 'object',
          description:
            'Optional structured metadata applied to every chunk indexed from this path. ' +
            'Values must be strings, numbers, or booleans. ' +
            'Example: {"project":"my-app","lang":"typescript"}',
          additionalProperties: { type: ['string', 'number', 'boolean'] },
        },
        chunk_context: {
          type: 'string',
          enum: ['off', 'header', 'llm'],
          description:
            'Situating-context prefix prepended to the *embedded* string (stored text stays the raw chunk). ' +
            '"header" (default): file, chunk i/n, line range, heading/symbol. ' +
            '"off": embed raw chunk only (pre-1.3.0). ' +
            '"llm": reserved; falls back to header unless a generator is configured. ' +
            'Env: LOGOSDB_CHUNK_CONTEXT.',
        },
      },
      required: ['path', 'namespace'],
    },
  },
  {
    name: 'logosdb_search',
    description:
      'Semantic search over a LogosDB namespace. Returns the most relevant stored texts ranked by similarity. ' +
      'Optional ISO 8601 bounds (`ts_from` / `ts_to`, inclusive) restrict candidates to a timestamp window. ' +
      'Optional `hybrid: true` blends ANN vector similarity with BM25-lite lexical matching (see `fusion`, `lexical_weight`). ' +
      'Optional `filter` applies structured metadata predicates to post-filter results (requires rows indexed with `tags`). ' +
      'Optional `allow` / `deny` are row-id sets (at most 4096 each) applied inside the engine. ' +
      'Optional `min_score` drops hits whose score is below the cutoff (same scale as the returned `score`).',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Natural-language search query' },
        namespace: { type: 'string', description: 'Collection name to search in' },
        top_k: { type: 'number', description: 'Number of results to return (default: 5)' },
        ts_from: {
          type: 'string',
          description:
            'Optional inclusive lower bound (ISO 8601). Omit with no `ts_to` for full-range search.',
        },
        ts_to: {
          type: 'string',
          description:
            'Optional inclusive upper bound (ISO 8601). Omit with no `ts_from` for full-range search.',
        },
        candidate_k: {
          type: 'number',
          description:
            'Internal candidate pool size for timestamp-windowed or filter/hybrid search (1..100000; default: 10 × top_k). Increase if recall is poor.',
        },
        hybrid: {
          type: 'boolean',
          description:
            'Enable hybrid retrieval: combine ANN vector score with BM25-lite lexical score. ' +
            'Default: false (pure ANN). When true, retrieves `candidate_k` ANN candidates then re-ranks using fusion.',
        },
        fusion: {
          type: 'string',
          enum: ['rrf', 'weighted'],
          description:
            '"rrf" (default): Reciprocal Rank Fusion — rank-based, score-distribution-free. ' +
            '"weighted": linear interpolation combined = (1−lexical_weight)·ann + lexical_weight·lexical.',
        },
        lexical_weight: {
          type: 'number',
          description:
            'Weight of the lexical score in "weighted" fusion mode. 0 = pure ANN, 1 = pure lexical. Default: 0.5.',
        },
        filter: {
          type: 'object',
          description:
            'Structured metadata predicate applied after ANN (and optional hybrid re-rank). ' +
            'Only rows indexed with matching `tags` are returned. ' +
            'Supports: equality {"key":"val"}, $eq, $ne, $in, $nin, $gt, $gte, $lt, $lte, $exists. ' +
            'Multiple keys are ANDed. Example: {"lang":"typescript","priority":{"$gte":2}}',
        },
        allow: {
          type: 'array',
          items: { type: 'number' },
          description:
            'Row ids the engine may return (at most 4096). Omit for no allow-list. LogosDB ≥ 1.7.0.',
        },
        deny: {
          type: 'array',
          items: { type: 'number' },
          description:
            'Row ids the engine must not return (at most 4096). LogosDB ≥ 1.7.0.',
        },
        min_score: {
          type: 'number',
          description:
            'Drop hits with score below this cutoff (compared to SearchHit.score). LogosDB ≥ 1.7.0.',
        },
        ef_search: {
          type: 'number',
          description:
            'Optional per-query HNSW search width (1..4096). Omit to use the namespace default beam.',
        },
      },
      required: ['query', 'namespace'],
    },
  },
  {
    name: 'logosdb_search_batch',
    description:
      'Embed several queries and search one namespace in one call (LogosDB search_batch, ≥ 1.7.0). ' +
      'Returns ids and scores per query. Does not return stored text; use logosdb_get for a row. ' +
      'At most 16 queries. Optional allow, deny, and min_score apply to every query.',
    inputSchema: {
      type: 'object',
      properties: {
        queries: {
          type: 'array',
          items: { type: 'string' },
          description: 'Natural-language queries (1 to 16)',
        },
        namespace: { type: 'string', description: 'Collection name to search in' },
        top_k: { type: 'number', description: 'Neighbors per query (default: 5)' },
        allow: {
          type: 'array',
          items: { type: 'number' },
          description: 'Row ids the engine may return (at most 4096)',
        },
        deny: {
          type: 'array',
          items: { type: 'number' },
          description: 'Row ids the engine must not return (at most 4096)',
        },
        min_score: {
          type: 'number',
          description: 'Drop hits with score below this cutoff',
        },
        ef_search: {
          type: 'number',
          description: 'Optional per-query HNSW search width (1..4096) applied to every query',
        },
        ts_from: { type: 'string', description: 'Optional inclusive lower bound (ISO 8601)' },
        ts_to: { type: 'string', description: 'Optional inclusive upper bound (ISO 8601)' },
      },
      required: ['queries', 'namespace'],
    },
  },
  {
    name: 'logosdb_get_many',
    description:
      'Fetch live embeddings for several row ids in one call (LogosDB get_many, ≥ 1.7.0). ' +
      'Returns vectors only, not text or timestamps. At most 32 ids. Use logosdb_get for one full row.',
    inputSchema: {
      type: 'object',
      properties: {
        namespace: { type: 'string', description: 'Collection name' },
        ids: {
          type: 'array',
          items: { type: 'number' },
          description: 'Row ids (1 to 32)',
        },
      },
      required: ['namespace', 'ids'],
    },
  },
  {
    name: 'logosdb_put_vectors',
    description:
      'Store precomputed embedding vectors (Neuralese) with a required producer tag. Text is optional. ' +
      'Use a separate namespace per model or layer.',
    inputSchema: {
      type: 'object',
      properties: {
        namespace: { type: 'string', description: 'Collection name' },
        vectors: {
          type: 'array',
          items: { type: 'array', items: { type: 'number' } },
          description: 'List of embedding vectors (each length must match producer.dim)',
        },
        texts: {
          type: 'array',
          items: { type: ['string', 'null'] },
          description: 'Optional per-row text metadata',
        },
        producer: {
          type: 'object',
          properties: {
            modelId: { type: 'string' },
            point: { type: 'string' },
            dim: { type: 'number' },
            dtype: { type: 'string', enum: ['float32', 'float16'] },
          },
          required: ['modelId', 'point', 'dim', 'dtype'],
        },
      },
      required: ['namespace', 'vectors', 'producer'],
    },
  },
  {
    name: 'logosdb_query_vectors',
    description:
      'Search with a precomputed query vector and required producer tag (Neuralese). Use another namespace for a different model or layer.',
    inputSchema: {
      type: 'object',
      properties: {
        namespace: { type: 'string', description: 'Collection name' },
        query: {
          type: 'array',
          items: { type: 'number' },
          description: 'Query embedding (length must match producer.dim)',
        },
        top_k: { type: 'number', description: 'Number of neighbors (default 10)' },
        producer: {
          type: 'object',
          properties: {
            modelId: { type: 'string' },
            point: { type: 'string' },
            dim: { type: 'number' },
            dtype: { type: 'string', enum: ['float32', 'float16'] },
          },
          required: ['modelId', 'point', 'dim', 'dtype'],
        },
      },
      required: ['namespace', 'query', 'producer'],
    },
  },
  {
    name: 'logosdb_list',
    description: 'List all available namespaces in the LogosDB store.',
    inputSchema: { type: 'object', properties: {}, required: [] },
  },
  {
    name: 'logosdb_info',
    description:
      'Return statistics for a namespace: counts, dimension, HNSW capacity/growth, tombstone_ratio, compact_hint, and operation counters (same keys as DB.stats()).',
    inputSchema: {
      type: 'object',
      properties: {
        namespace: { type: 'string', description: 'Collection name' },
      },
      required: ['namespace'],
    },
  },
  {
    name: 'logosdb_get',
    description:
      'Fetch a live row by integer id from a namespace (logosdb ≥ 1.2.0). Returns id, embedding, text, and timestamp. ' +
      'Fails if the id is out of range or tombstoned. Use after search/index when you need the stored vector, not only the text hit.',
    inputSchema: {
      type: 'object',
      properties: {
        namespace: { type: 'string', description: 'Collection name' },
        id: { type: 'number', description: 'Row ID (from index/search)' },
      },
      required: ['namespace', 'id'],
    },
  },
  {
    name: 'logosdb_delete',
    description:
      'Delete one entry from a namespace. Provide **either** numeric `id` (from index/search) **or** `query` to semantically match: ' +
      'embed `query`, run similarity search, then delete the hit at `match_rank` (0-based, default 0). Use `search_top_k` to widen the pool (default 10, max 50).',
    inputSchema: {
      type: 'object',
      properties: {
        namespace: { type: 'string', description: 'Collection name' },
        id: { type: 'number', description: 'Row ID to delete (omit if using `query`)' },
        query: {
          type: 'string',
          description: 'Natural-language query to locate a row to delete (omit if using `id`)',
        },
        search_top_k: {
          type: 'number',
          description: 'When using `query`: how many neighbors to consider (default 10, max 50)',
        },
        match_rank: {
          type: 'number',
          description: 'When using `query`: which hit to delete, 0 = best match (default 0)',
        },
      },
      required: ['namespace'],
    },
  },
];

// ── Server ────────────────────────────────────────────────────────────────────

const server = new Server({ name: 'logosdb', version: PACKAGE_VERSION }, { capabilities: { tools: {} } });

server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: TOOLS }));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args = {} } = request.params;
  const workspaceRoots = clientWorkspaceRoots(request.params._meta);

  try {
    switch (name) {
      // ── logosdb_index ──────────────────────────────────────────────────────
      case 'logosdb_index': {
        const rawText = String(args.text ?? '');
        if (!rawText) throw new Error('"text" is required');
        const text = validateUserText(rawText, 'text');
        const namespace = String(args.namespace ?? '');
        const metadata = validateMetadata(args.metadata ? String(args.metadata) : undefined);
        const tags: Tags | undefined =
          args.tags != null ? validateTags(args.tags) : undefined;

        if (!namespace) throw new Error('"namespace" is required');

        ensureEmbeddingsConfigured();
        // Namespace quota: store.list() (readdirSync) is only paid when the limit is set
        if (quotaCfg.maxNamespaces > 0) checkNsQuota(store.list(), namespace, quotaCfg);
        const vec = await embed(text, embCfg);
        const db = store.open(namespace, vec.length);
        // Vector quota: O(1) counter check before the put
        checkVectorQuota(db.countLive(), 1, namespace, quotaCfg);
        let stored = metadata ? `${text}\n[${metadata}]` : text;
        if (tags) stored = serializeTags(stored, tags);
        const id = db.put(vec, stored, new Date().toISOString());

        return ok({ id, indexed: true, namespace, chars: text.length, tags: tags ?? null });
      }

      // ── logosdb_index_file ─────────────────────────────────────────────────
      case 'logosdb_index_file': {
        const inputPath = String(args.path ?? '');
        const namespace = String(args.namespace ?? '');
        const chunkSize = clampChunkSize(
          typeof args.chunk_size === 'number' ? args.chunk_size : CHUNK_SIZE,
          CHUNK_SIZE,
        );
        const chunkingRaw = typeof args.chunking === 'string' ? args.chunking.trim().toLowerCase() : null;
        const chunkMode: ChunkMode =
          chunkingRaw === 'auto' ||
          chunkingRaw === 'line' ||
          chunkingRaw === 'section' ||
          chunkingRaw === 'legacy'
            ? (chunkingRaw as ChunkMode)
            : CHUNK_MODE_DEFAULT;
        const incremental = Boolean(args.incremental);
        const respectGitignore =
          args.respect_gitignore === undefined
            ? respectGitignoreDefault()
            : Boolean(args.respect_gitignore);
        const fileTags: Tags | undefined =
          args.tags != null ? validateTags(args.tags) : undefined;
        const chunkContext: ChunkContextMode =
          args.chunk_context != null
            ? resolveChunkContextMode(String(args.chunk_context))
            : CHUNK_CONTEXT_DEFAULT;

        if (!inputPath) throw new Error('"path" is required');
        if (!namespace) throw new Error('"namespace" is required');

        ensureEmbeddingsConfigured();
        // Namespace quota: store.list() (readdirSync) is only paid when the limit is set
        if (quotaCfg.maxNamespaces > 0) checkNsQuota(store.list(), namespace, quotaCfg);

        const absPath = resolveIndexablePath(inputPath, workspaceRoots);
        const stat = fs.statSync(absPath);
        const filesToIndex = stat.isDirectory()
          ? collectFilesSafe(absPath, { respectGitignore, extraRoots: workspaceRoots })
          : [absPath];

        if (filesToIndex.length === 0) {
          return ok({
            indexed: 0,
            files: 0,
            namespace,
            path: absPath,
            incremental,
            respect_gitignore: respectGitignore,
            skipped_files: 0,
            indexed_files: 0,
            pruned_files: 0,
          });
        }

        const manFile = manifestPath(LOGOSDB_PATH, namespace);
        const manifest: FileIndexManifest = incremental
          ? loadManifest(manFile)
          : { version: MANIFEST_VERSION, files: {} };

        const BATCH = 96;
        const ts = new Date().toISOString();
        let totalChunks = 0;
        let firstVecLen = embCfg.dim;
        let db: ReturnType<typeof store.open> | null = null;
        let skippedFiles = 0;
        let indexedFiles = 0;
        let prunedFiles = 0;

        const openDb = (dim: number) => {
          if (!db) db = store.open(namespace, dim);
          return db;
        };

        if (incremental && stat.isDirectory()) {
          openDb(embCfg.dim);
          prunedFiles = pruneRemovedPaths(absPath, new Set(filesToIndex), manifest, db!);
        }

        for (const filePath of filesToIndex) {
          let st: fs.Stats;
          try {
            st = fs.statSync(filePath);
          } catch {
            continue;
          }
          const mtimeMs = Math.trunc(st.mtimeMs);
          const fileSize = st.size;

          const prev = incremental ? manifest.files[filePath] : undefined;
          if (
            incremental &&
            prev &&
            prev.mtimeMs === mtimeMs &&
            prev.size === fileSize &&
            prev.chunkSize === chunkSize &&
            (prev.chunkMode ?? 'auto') === chunkMode &&
            (prev.chunkContext ?? 'off') === chunkContext
          ) {
            skippedFiles++;
            continue;
          }

          if (incremental && prev?.ids?.length) {
            openDb(embCfg.dim);
            for (const id of prev.ids) {
              try {
                db!.delete(id);
              } catch {
                /* row may already be deleted */
              }
            }
            delete manifest.files[filePath];
          }

          let content: string;
          try {
            content = readFileBoundedUtf8(filePath);
          } catch {
            continue;
          }

          const fileChunks = chunk(content, {
            targetChars: chunkSize,
            mode: chunkMode,
            filePath,
          });
          const resolvedMode = resolveChunkMode({ mode: chunkMode, filePath });
          const texts = fileChunks.map((c) => c.text);
          const embedTexts = fileChunks.map((c, i) =>
            embedTextForChunk(
              chunkContext,
              {
                filePath,
                chunkIndex: i,
                chunkCount: fileChunks.length,
                chunk: c,
                resolvedMode,
                namespace,
                tags: fileTags,
              },
              c.text,
            ),
          );

          const allVecs: number[][] = [];
          for (let i = 0; i < embedTexts.length; i += BATCH) {
            const batch = embedTexts.slice(i, i + BATCH);
            const vecs = await embedBatch(batch, embCfg);
            allVecs.push(...vecs);
          }

          if (allVecs.length === 0) continue;
          firstVecLen = allVecs[0].length;
          openDb(firstVecLen);

          const n = texts.length;
          const labels: string[] = new Array(n);
          for (let i = 0; i < n; i++) {
            const piece = fileChunks[i]!;
            let label = `[file:${filePath}]`;
            if (piece.lineStart != null && piece.lineEnd != null) {
              label += `[lines:${piece.lineStart}-${piece.lineEnd}]`;
            }
            if (piece.heading) {
              label += `[symbol:${piece.heading.replace(/[[\]]/g, '').slice(0, 120)}]`;
            }
            label += `[chunk:${i}/${n}] ${texts[i]}`;
            if (fileTags) label = serializeTags(label, fileTags);
            labels[i] = label;
          }

          // Flatten [[f0,f1,...], [f0,f1,...], ...] → [f0,f1,...,f0,f1,...] for putBatch
          const flatVecs = new Array<number>(n * firstVecLen);
          for (let i = 0; i < n; i++) {
            const vec = allVecs[i]!;
            for (let d = 0; d < firstVecLen; d++) {
              flatVecs[i * firstVecLen + d] = vec[d]!;
            }
          }
          const timestamps: string[] = new Array(n).fill(ts);
          // Vector quota: check before committing this file's chunks
          checkVectorQuota(db!.countLive(), n, namespace, quotaCfg);
          const ids = db!.putBatch(flatVecs, n, labels, timestamps);
          totalChunks += texts.length;
          indexedFiles++;

          if (incremental) {
            manifest.files[filePath] = {
              mtimeMs,
              size: fileSize,
              chunkSize,
              chunkMode,
              chunkContext,
              ids,
            };
          }
        }

        if (incremental) {
          saveManifest(manFile, manifest);
        }

        return ok({
          indexed: totalChunks,
          files: filesToIndex.length,
          namespace,
          path: absPath,
          incremental,
          chunking: chunkMode,
          chunk_context: chunkContext,
          respect_gitignore: respectGitignore,
          skipped_files: incremental ? skippedFiles : 0,
          indexed_files: indexedFiles,
          pruned_files: incremental ? prunedFiles : 0,
          tags: fileTags ?? null,
        });
      }

      // ── logosdb_search ─────────────────────────────────────────────────────
      case 'logosdb_search': {
        const rawQuery = String(args.query ?? '');
        if (!rawQuery) throw new Error('"query" is required');
        const query = validateUserText(rawQuery, 'query');
        const namespace = String(args.namespace ?? '');
        const topK = clampTopK(typeof args.top_k === 'number' ? args.top_k : 5);
        const tsFromRaw = args.ts_from != null ? String(args.ts_from).trim() : '';
        const tsToRaw = args.ts_to != null ? String(args.ts_to).trim() : '';
        const tsFrom = tsFromRaw || undefined;
        const tsTo = tsToRaw || undefined;
        const useTsWindow = tsFrom !== undefined || tsTo !== undefined;

        const useHybrid = Boolean(args.hybrid);
        const fusion = (args.fusion === 'weighted' ? 'weighted' : 'rrf') as FusionStrategy;
        const lexicalWeight =
          typeof args.lexical_weight === 'number'
            ? Math.min(1, Math.max(0, args.lexical_weight))
            : 0.5;

        const filter: FilterPredicate | undefined =
          args.filter != null ? validateFilter(args.filter) : undefined;
        const allow = parseIdList(args.allow, 'allow');
        const deny = parseIdList(args.deny, 'deny');
        const minScore = parseMinScore(args.min_score);
        const efSearch = parseEfSearch(args.ef_search);

        // When hybrid or filter is active, fetch a larger candidate pool first.
        const needsPool = useHybrid || filter !== undefined;
        const explicitCandidateK = parseCandidateK(args.candidate_k);
        let candidateK =
          explicitCandidateK !== undefined ? explicitCandidateK : topK * 10;
        if (candidateK < topK) candidateK = topK * 10;
        // Number of ANN results to retrieve before re-ranking / filtering.
        const annK = needsPool ? candidateK : topK;
        // Internal ts-range candidate pool must be strictly larger than the ANN output count
        // so the timestamp filter has room to reject candidates.  When needsPool is active
        // annK == candidateK, so multiply by 10; otherwise use candidateK as-is.
        const tsCandidateK = needsPool ? annK * 10 : candidateK;

        const useEngineFilter =
          allow !== undefined ||
          deny !== undefined ||
          minScore !== undefined ||
          efSearch !== undefined;
        const useFilteredAnn = useEngineFilter || (useTsWindow && efSearch !== undefined);

        if (tsCandidateK > MAX_CANDIDATE_K) {
          throw new Error('candidate_k pool exceeds 100000');
        }
        if (useFilteredAnn) {
          const filteredK = useTsWindow ? tsCandidateK : annK;
          if (filteredK > MAX_FILTER_K) {
            throw new Error('filtered k exceeds 4096');
          }
        }

        if (!namespace) throw new Error('"namespace" is required');

        ensureEmbeddingsConfigured();
        const vec = await embed(query, embCfg);

        let db;
        try {
          db = store.get(namespace);
        } catch {
          const nsPath = path.join(LOGOSDB_PATH, namespace);
          if (!fs.existsSync(nsPath)) {
            return ok({ results: [], message: `Namespace "${namespace}" does not exist.` });
          }
          db = store.open(namespace, vec.length);
        }

        // 1. ANN retrieval. Id allow/deny, min_score, and ef_search run inside the engine (1.7.0+).
        let hits = useFilteredAnn
          ? db.search(vec, {
              k: useTsWindow ? tsCandidateK : annK,
              allow,
              deny,
              minScore,
              tsFrom: useTsWindow ? tsFrom : undefined,
              tsTo: useTsWindow ? tsTo : undefined,
              efSearch,
            })
          : useTsWindow
            ? db.searchTsRange(vec, { topK: annK, tsFrom, tsTo, candidateK: tsCandidateK })
            : db.search(vec, annK);

        // 2. Hybrid re-rank (operates on the full candidate pool, trims to topK)
        const isHybridResult = useHybrid && hits.length > 0;
        if (isHybridResult) {
          hits = hybridRerank(hits, query, filter ? annK : topK, {
            fusion,
            lexical_weight: lexicalWeight,
          });
        }

        // 3. Filter by metadata predicates (post-ANN / post-hybrid)
        if (filter !== undefined) {
          hits = hits
            .filter((h) => matchesFilter(parseTags(h.text), filter))
            .slice(0, topK);
        }

        // 4. Final trim (in case neither hybrid nor filter trimmed to topK)
        if (!isHybridResult && filter === undefined) {
          hits = hits.slice(0, topK);
        }

        const results = hits.map((h) => {
          const tags = parseTags(h.text);
          const base = {
            id: h.id,
            score: Math.round(h.score * 10000) / 10000,
            text: h.text,
            timestamp: h.timestamp,
            tags: tags ?? undefined,
          };
          if (isHybridResult && 'hybrid_score' in h) {
            const hh = h as unknown as { ann_score: number; lexical_score: number; hybrid_score: number };
            return {
              ...base,
              ann_score: hh.ann_score,
              lexical_score: hh.lexical_score,
              hybrid_score: hh.hybrid_score,
            };
          }
          return base;
        });

        return ok({
          results,
          namespace,
          query,
          ts_from: tsFrom ?? null,
          ts_to: tsTo ?? null,
          timestamp_filter: useTsWindow,
          hybrid: useHybrid,
          fusion: useHybrid ? fusion : null,
          filter: filter ?? null,
          allow: allow ?? null,
          deny: deny ?? null,
          min_score: minScore ?? null,
          ef_search: efSearch ?? null,
        });
      }

      // ── logosdb_search_batch ───────────────────────────────────────────────
      case 'logosdb_search_batch': {
        if (!Array.isArray(args.queries) || args.queries.length === 0) {
          throw new Error('"queries" must be a non-empty array of strings');
        }
        if (args.queries.length > 16) throw new Error('"queries" supports at most 16 strings');
        const queries = args.queries.map((q, i) => {
          const text = validateUserText(String(q ?? ''), `queries[${i}]`);
          if (!text) throw new Error(`"queries[${i}]" is required`);
          return text;
        });
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');
        const topK = clampTopK(typeof args.top_k === 'number' ? args.top_k : 5);
        const allow = parseIdList(args.allow, 'allow');
        const deny = parseIdList(args.deny, 'deny');
        const minScore = parseMinScore(args.min_score);
        const efSearch = parseEfSearch(args.ef_search);
        const tsFromRaw = args.ts_from != null ? String(args.ts_from).trim() : '';
        const tsToRaw = args.ts_to != null ? String(args.ts_to).trim() : '';

        ensureEmbeddingsConfigured();
        const vecs = await embedBatch(queries, embCfg);
        const nsPath = path.join(LOGOSDB_PATH, namespace);
        if (!fs.existsSync(nsPath)) {
          return ok({
            namespace,
            top_k: topK,
            results: queries.map((query) => ({ query, hits: [] })),
            message: `Namespace "${namespace}" does not exist.`,
          });
        }
        const db = openNamespace(namespace, vecs[0]!.length);
        const batch = db.searchBatch(vecs, topK, {
          allow,
          deny,
          minScore,
          efSearch,
          tsFrom: tsFromRaw || undefined,
          tsTo: tsToRaw || undefined,
        });
        const results = queries.map((query, qi) => {
          const ids = batch.ids[qi] ?? [];
          const scores = batch.scores[qi] ?? [];
          const hits = [];
          for (let j = 0; j < ids.length; j++) {
            const id = ids[j];
            const score = scores[j];
            if (id == null || score == null || Number.isNaN(score)) continue;
            hits.push({ id, score: Math.round(score * 10000) / 10000 });
          }
          return { query, hits };
        });
        return ok({
          namespace,
          top_k: topK,
          allow: allow ?? null,
          deny: deny ?? null,
          min_score: minScore ?? null,
          results,
        });
      }

      // ── logosdb_get_many ───────────────────────────────────────────────────
      case 'logosdb_get_many': {
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');
        const ids = parseIdList(args.ids, 'ids');
        if (!ids || ids.length === 0) throw new Error('"ids" must be a non-empty array');
        if (ids.length > 32) throw new Error('"ids" supports at most 32 ids');

        const nsPath = path.join(LOGOSDB_PATH, namespace);
        if (!fs.existsSync(nsPath)) {
          throw new Error(`Namespace "${namespace}" does not exist.`);
        }
        const db = openNamespace(namespace, embCfg.dim);
        const vectors = db.getMany(ids);
        return ok({
          namespace,
          rows: ids.map((id, i) => ({
            id,
            dim: vectors[i]?.length ?? 0,
            embedding: vectors[i] ?? [],
          })),
        });
      }

      // ── logosdb_list ───────────────────────────────────────────────────────
      case 'logosdb_list': {
        const namespaces = store.list();
        const stats = store.openStatsSnapshot();
        const quota = {
          max_vectors_per_ns: quotaCfg.maxVectorsPerNs || null,
          max_namespaces: quotaCfg.maxNamespaces || null,
        };
        return ok({
          namespaces: namespaces.map((ns) => ({
            name: ns,
            ...(stats[ns] !== undefined
              ? { count_live: stats[ns]!.countLive, dim: stats[ns]!.dim }
              : {}),
          })),
          count: namespaces.length,
          path: LOGOSDB_PATH,
          quota,
        });
      }

      // ── logosdb_put_vectors ────────────────────────────────────────────────
      case 'logosdb_put_vectors': {
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');
        const producer = parseProducerTag(args.producer);
        const vectors = args.vectors as number[][];
        if (!Array.isArray(vectors) || vectors.length === 0) {
          throw new Error('"vectors" must be a non-empty array');
        }
        const texts =
          args.texts === undefined
            ? undefined
            : (args.texts as (string | null)[]).map((t) => (t == null ? null : String(t)));
        const ids = putVectors(store, { namespace, vectors, texts, producer });
        return ok({ namespace, ids, count: ids.length });
      }

      // ── logosdb_query_vectors ──────────────────────────────────────────────
      case 'logosdb_query_vectors': {
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');
        const producer = parseProducerTag(args.producer);
        const query = args.query as number[];
        if (!Array.isArray(query)) throw new Error('"query" must be an array of numbers');
        const topK = clampTopK(typeof args.top_k === 'number' ? args.top_k : 10);
        const hits = queryVectors(store, { namespace, query, producer, topK });
        return ok({ namespace, hits });
      }

      // ── logosdb_info ───────────────────────────────────────────────────────
      case 'logosdb_info': {
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');

        const nsPath = path.join(LOGOSDB_PATH, namespace);
        if (!fs.existsSync(nsPath)) {
          throw new Error(`Namespace "${namespace}" does not exist.`);
        }

        // Open with placeholder dim; LogosDB restores dim from its header
        const db = store.open(namespace, embCfg.dim);
        const stats = db.stats();
        const prod = db.producer();
        return ok({
          namespace,
          count: db.count(),
          countLive: db.countLive(),
          dim: db.dim(),
          path: nsPath,
          stats,
          ...(prod
            ? {
                producer_model_id: prod.modelId,
                producer_point: prod.point,
                producer_dim: prod.dim,
                producer_dtype: prod.dtype === 1 ? 'float16' : 'float32',
              }
            : {}),
        });
      }

      // ── logosdb_get ────────────────────────────────────────────────────────
      case 'logosdb_get': {
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');
        const id = typeof args.id === 'number' ? args.id : parseInt(String(args.id), 10);
        if (isNaN(id)) throw new Error('"id" must be a number');

        const nsPath = path.join(LOGOSDB_PATH, namespace);
        if (!fs.existsSync(nsPath)) {
          throw new Error(`Namespace "${namespace}" does not exist.`);
        }

        let db: ReturnType<typeof store.open>;
        try {
          db = store.get(namespace);
        } catch {
          // Placeholder dim; LogosDB restores dim from its header (same as logosdb_info).
          db = store.open(namespace, embCfg.dim);
        }

        const row = db.get(id);
        return ok({
          namespace,
          id: row.id,
          text: row.text,
          timestamp: row.timestamp,
          dim: row.embedding.length,
          embedding: row.embedding,
        });
      }

      // ── logosdb_delete ─────────────────────────────────────────────────────
      case 'logosdb_delete': {
        const namespace = String(args.namespace ?? '');
        if (!namespace) throw new Error('"namespace" is required');

        const rawQuery = args.query != null ? String(args.query).trim() : '';
        const hasId = args.id !== undefined && args.id !== null;

        if (rawQuery && hasId) {
          throw new Error('Provide either `id` or `query`, not both');
        }
        if (!rawQuery && !hasId) {
          throw new Error('Provide either `id` (row id) or `query` (semantic match)');
        }

        if (rawQuery) {
          ensureEmbeddingsConfigured();
          const searchTopK = (() => {
            const n = typeof args.search_top_k === 'number' ? Math.trunc(args.search_top_k) : 10;
            return Math.min(50, Math.max(1, n));
          })();
          const matchRank = (() => {
            const n = typeof args.match_rank === 'number' ? Math.trunc(args.match_rank) : 0;
            return Math.max(0, n);
          })();

          const vec = await embed(rawQuery, embCfg);
          let db: ReturnType<typeof store.open>;
          try {
            db = store.get(namespace);
            if (vec.length !== db.dim()) {
              throw new Error(
                `Embedding dimension ${vec.length} does not match namespace dim ${db.dim()}`,
              );
            }
          } catch {
            const nsPath = path.join(LOGOSDB_PATH, namespace);
            if (!fs.existsSync(nsPath)) {
              throw new Error(`Namespace "${namespace}" does not exist.`);
            }
            db = store.open(namespace, vec.length);
          }

          const hits = db.search(vec, searchTopK);
          if (hits.length === 0) {
            throw new Error('No vectors matched the query; nothing to delete');
          }
          if (matchRank >= hits.length) {
            throw new Error(
              `match_rank ${matchRank} is out of range (only ${hits.length} hit(s); use 0..${hits.length - 1})`,
            );
          }
          const target = hits[matchRank]!;
          db.delete(target.id);
          return ok({
            deleted: true,
            namespace,
            id: target.id,
            mode: 'semantic',
            query: rawQuery,
            match_rank: matchRank,
            score: Math.round(target.score * 10000) / 10000,
          });
        }

        let db: ReturnType<typeof store.open>;
        try {
          db = store.get(namespace);
        } catch {
          throw new Error(
            `Namespace "${namespace}" is not open. Index or search in it first (or use \`query\` delete).`,
          );
        }
        const id = typeof args.id === 'number' ? args.id : parseInt(String(args.id), 10);
        if (isNaN(id)) throw new Error('"id" must be a number');
        db.delete(id);
        return ok({ deleted: true, namespace, id, mode: 'by_id' });
      }

      default:
        throw new Error(`Unknown tool: ${name}`);
    }
  } catch (err) {
    return {
      content: [{ type: 'text', text: `Error: ${(err as Error).message}` }],
      isError: true,
    };
  }
});

// ── Helpers ───────────────────────────────────────────────────────────────────

function ok(data: unknown) {
  return { content: [{ type: 'text', text: JSON.stringify(data, null, 2) }] };
}

const MAX_ID_FILTER = 4096;

function parseIdList(value: unknown, label: string): number[] | undefined {
  if (value == null) return undefined;
  if (!Array.isArray(value)) throw new Error(`"${label}" must be an array of ids`);
  if (value.length === 0) return undefined;
  if (value.length > MAX_ID_FILTER) {
    throw new Error(`"${label}" supports at most ${MAX_ID_FILTER} ids`);
  }
  return value.map((item, i) => {
    const n = typeof item === 'number' ? item : Number(item);
    if (!Number.isInteger(n) || n < 0) {
      throw new Error(`"${label}[${i}]" must be a non-negative integer`);
    }
    return n;
  });
}

function parseMinScore(value: unknown): number | undefined {
  if (value == null) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error('"min_score" must be a finite number');
  }
  return value;
}

function openNamespace(namespace: string, dim: number) {
  try {
    return store.get(namespace);
  } catch {
    const nsPath = path.join(LOGOSDB_PATH, namespace);
    if (!fs.existsSync(nsPath)) {
      throw new Error(`Namespace "${namespace}" does not exist.`);
    }
    return store.open(namespace, dim);
  }
}

function ensureEmbeddingsConfigured() {
  if (embCfg.provider === 'openai' || embCfg.provider === 'voyage') {
    if (!embCfg.apiKey) {
      throw new Error(
        'No embedding API key configured. Set OPENAI_API_KEY (or VOYAGE_API_KEY with EMBEDDING_PROVIDER=voyage).',
      );
    }
  }
}

// ── Main ──────────────────────────────────────────────────────────────────────

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  process.stderr.write(
    `[logosdb-mcp] ${PACKAGE_VERSION} started. Store: ${LOGOSDB_PATH}, provider: ${embCfg.provider}\n`,
  );
}

process.on('SIGINT', () => {
  store.closeAll();
  process.exit(0);
});
process.on('SIGTERM', () => {
  store.closeAll();
  process.exit(0);
});

main().catch((err) => {
  process.stderr.write(`[logosdb-mcp] Fatal: ${err.message}\n`);
  process.exit(1);
});
