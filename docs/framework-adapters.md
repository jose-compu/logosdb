# Framework adapters (1.13.0)

LogosDB ships optional integrations on top of the C++ core. Metadata is stored as a `[tags:{...}]` suffix on the text field (same contract as the MCP server). Caller ids round-trip so delete can use the id returned from add.

## Python VectorClient

`from logosdb import VectorClient` exposes `upsert`, `query`, `fetch`, `delete`, and `stats` with namespace subdirectories under a root path.

## LangChain

`pip install 'logosdb[langchain]'` then `from logosdb import LogosDBVectorStore`. Embeddings are caller-supplied. Constructor `embedding=` enables text search without passing an embedding each call. `max_marginal_relevance_search` is available.

## LlamaIndex

`pip install 'logosdb[llama-index]'` (alias `logosdb[llamaindex]`) then `from logosdb import LogosDBIndex`. The store subclasses `BasePydanticVectorStore`. Equality `MetadataFilters` only (AND). `clear()` is not implemented. Use one writer per database directory.

## LangChain.js

`npm install logosdb @langchain/core` then `require('logosdb/langchain')`. `@langchain/core` remains an optional peer dependency on the base package.

Default embedder in samples remains `sentence-transformers/all-MiniLM-L6-v2` when you bring your own embedding model.