import type { NamespaceStore, ProducerTag } from './store.js';

function dtypeNum(dtype: ProducerTag['dtype']): number {
  return dtype === 'float16' ? 1 : 0;
}

function producerFromTag(tag: ProducerTag): {
  modelId: string;
  point: string;
  dim: number;
  dtype: number;
} {
  return {
    modelId: tag.modelId,
    point: tag.point,
    dim: tag.dim,
    dtype: dtypeNum(tag.dtype),
  };
}

export function putVectors(
  store: NamespaceStore,
  args: {
    namespace: string;
    vectors: number[][];
    texts?: (string | null)[];
    producer: ProducerTag;
  },
): number[] {
  const { namespace, vectors, texts, producer } = args;
  if (!vectors.length) return [];
  const dim = producer.dim;
  for (let i = 0; i < vectors.length; i++) {
    if (vectors[i].length !== dim) {
      throw new Error(`vectors[${i}].length must equal producer.dim (${dim})`);
    }
  }
  const db = store.open(namespace, dim, {
    producer,
    dtype: dtypeNum(producer.dtype),
  });
  db.checkProducer(producerFromTag(producer));
  if (texts === undefined) {
    return db.putBatch(vectors.flat(), vectors.length);
  }
  const textsArr = texts.map((t) => (t == null ? undefined : t));
  return db.putBatch(vectors.flat(), vectors.length, textsArr);
}

export function queryVectors(
  store: NamespaceStore,
  args: {
    namespace: string;
    query: number[];
    producer: ProducerTag;
    topK?: number;
  },
): { id: number; score: number; text: string | null }[] {
  const { namespace, query, producer, topK = 10 } = args;
  if (query.length !== producer.dim) {
    throw new Error(`query.length must equal producer.dim (${producer.dim})`);
  }
  const db = store.open(namespace, producer.dim, {
    producer,
    dtype: dtypeNum(producer.dtype),
  });
  db.checkProducer(producerFromTag(producer));
  const hits = db.search(query, topK);
  return hits.map((h) => ({
    id: h.id,
    score: h.score,
    text: h.text == null ? null : h.text,
  }));
}