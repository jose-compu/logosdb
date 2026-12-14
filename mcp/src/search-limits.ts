/** Matches C `LOGOSDB_EF_SEARCH_MAX` (documented on MCP search tools). */
export const MAX_EF_SEARCH = 4096;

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