# n8n-nodes-logosdb

Community **n8n** nodes for **[LogosDB](https://github.com/jose-compu/logosdb)**: insert, search, delete, and database info against a local LogosDB directory (via the **`logosdb`** native npm package).

## Operations

Requires **logosdb 1.14.0** or a later 1.x release.

| Operation | Description |
|---|---|
| Insert | Embed text and add a new entry |
| Search | Find similar entries, optionally filtering by payload label and tag bits |
| Delete | Delete an entry by row ID |
| Info | Get database statistics |
| Replace | Replace an existing entry in place, keeping its row ID |
| Upsert by Key | Insert or update an entry identified by an external string key (experimental) |
| Get by Key | Get an entry by external key; returns `found: false` if it does not exist (experimental) |
| Delete by Key | Delete an entry by external key (experimental) |
| Set Payload | Overwrite the payload (`label`, numeric value, `tagBits`, `flags`) of an entry selected by row ID or external key (experimental) |
| Get Payload | Read an entry's payload, or `null` if none is set (experimental) |

Tag bits accept decimal or hexadecimal strings, for example `3` or `0x3`.
Returned `tagBits` are decimal strings so that all 64 bits survive JSON serialization.

## Monorepo layout

This package lives under the LogosDB repo **`n8n/`**. The root **`package.json`** lists **`n8n`** as an npm workspace so **`logosdb`** resolves from **`../nodejs/`** after `npm install` at the repo root. See the main **[CONTRIBUTING.md](../CONTRIBUTING.md)** for workspace install and publish order.

## Development

From the **repository root**:

```bash
npm install
npm run build -w n8n-nodes-logosdb
```

From **`n8n/`** alone (after dependencies are installed):

```bash
npm run build
npm run lint
npm test
```

## Publishing

Published to npm as **`n8n-nodes-logosdb`**. Release the **`logosdb`** native package first so **`^`** semver dependencies resolve on the registry.
