/** Matches C `LOGOSDB_EF_SEARCH_MAX` (documented on MCP search tools). */
export const MAX_EF_SEARCH = 4096;

/** Matches C `LOGOSDB_CANDIDATE_K_MAX`. */
export const MAX_CANDIDATE_K = 100000;

/** Matches C `LOGOSDB_FILTER_MAX_K`. */
export const MAX_FILTER_K = 4096;

/** Explicit candidate_k. undefined means the caller omitted it. */
export function parseCandidateK(value: unknown): number | undefined {
  if (value == null) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error('"candidate_k" must be a finite number');
  }
  const k = Math.trunc(value);
  if (k < 1 || k > MAX_CANDIDATE_K) {
    throw new Error(`"candidate_k" must be from 1 to ${MAX_CANDIDATE_K}`);
  }
  return k;
}

/** Optional per-query HNSW beam forwarded to the Node `efSearch` option. */
export function parseEfSearch(value: unknown): number | undefined {
  if (value == null) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error('"ef_search" must be a finite number');
  }
  const ef = Math.trunc(value);
  if (ef < 1 || ef > MAX_EF_SEARCH) {
    throw new Error(`"ef_search" must be from 1 to ${MAX_EF_SEARCH}`);
  }
  return ef;
}