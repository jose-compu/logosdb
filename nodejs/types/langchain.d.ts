import type { Document } from '@langchain/core/documents';
import type { EmbeddingsInterface } from '@langchain/core/embeddings';
import type { VectorStore } from '@langchain/core/vectorstores';

export declare class LogosDBVectorStore extends VectorStore {
  constructor(
    embeddings: EmbeddingsInterface,
    options: {
      path: string;
      dim: number;
      namespace?: string;
      modelId?: string | null;
      useCosine?: boolean;
    },
  );

  _vectorstoreType(): string;
  addVectors(vectors: number[][], documents: Document[]): Promise<string[]>;
  addDocuments(documents: Document[]): Promise<string[]>;
  similaritySearchVectorWithScore(
    query: number[],
    k: number,
    filter?: Record<string, unknown>,
  ): Promise<[Document, number][]>;
  similaritySearch(
    query: string,
    k: number,
    filter?: Record<string, unknown>,
  ): Promise<Document[]>;
  similaritySearchWithScore(
    query: string,
    k: number,
    filter?: Record<string, unknown>,
  ): Promise<[Document, number][]>;
  delete(params: { ids: string[] }): Promise<void>;
}