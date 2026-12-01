# Deploy the backend with Docker

Runs Postgres (pgvector), the Python indexer and the Spring API with one command.
Tested on an arm64 Mac (Docker 27, Compose 2.32) and on an x86 Hetzner Cloud CX23 (Docker CE image).
The Hetzner run used the stack before the API key was added; the API key setup is tested on the Mac only.

## Layout

Clone both repos side by side:

```
<dir>/rag-indexer     # this repo, holds deploy/
<dir>/rag-assistant   # the Spring API, built from here, not changed
```

| Service | Port | Public |
|---|---|---|
| `db` (pgvector/pgvector:pg17) | 5432 | no |
| `indexer` (FastAPI) | 8000 | no, only the API calls it |
| `assistant` (Spring) | 8080 | no, bound to 127.0.0.1 |
| `caddy` (only with `--profile https`) | 80, 443 | yes, HTTPS in front of the API |

## Run

```bash
cd rag-indexer/deploy
cp .env.example .env        # fill in DB_PASSWORD, ANTHROPIC_API_KEY and APP_API_KEYS
docker compose up -d --build
docker compose ps           # all three should be up / healthy
KEY=<one of APP_API_KEYS>
curl -H "X-API-Key: $KEY" localhost:8080/repos   # [] on a fresh DB, 401 without the key
```

Liquibase (in the Spring app) creates the schema, tables and the `vector` extension on first start.

## Server with HTTPS

Needs a DNS name pointing at the server and ports 80 + 443 open (80 is used for the Let's Encrypt check).

```bash
# in .env: APP_DOMAIN=<your name>, e.g. my-name.duckdns.org
docker compose --profile https up -d --build
curl -H "X-API-Key: $KEY" https://$APP_DOMAIN/repos
```

Caddy (`Caddyfile`) gets and renews the certificate by itself and keeps it in the `caddy_data` volume.
Without `--profile https` Caddy does not start, so local runs stay on `localhost:8080`.

## Quick check

```bash
KEY=<one of APP_API_KEYS>
curl -X POST localhost:8080/repos -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"gitUrl":"https://github.com/pallets/itsdangerous.git"}'
curl -H "X-API-Key: $KEY" localhost:8080/repos/<repoId>   # wait for status DONE
curl -X POST localhost:8080/repos/<repoId>/ask -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"question":"How does the Signer create a signature?"}'
```

## Public UI

A Next.js page on Vercel (separate project `rag-ui`) calls this API through server-side routes
that add the `X-API-Key`; the key never reaches the browser. Live at https://rag-ui-ten.vercel.app.
The API rejects GitHub repos over 500 MB (GitHub-reported size) before indexing.

## Daily cleanup (public demo)

`cleanup.sh` deletes every repo except the demo repo (itsdangerous), with its files, chunks and
embeddings, in one transaction (`cleanup.sql`). Repos still `INDEXING` are skipped.
On the server it runs from cron at 00:00 UTC (05:30 IST), when the daily rate limits reset too:

```
0 0 * * * /opt/rag/rag-indexer/deploy/cleanup.sh >> /var/log/rag-cleanup.log 2>&1
```

## Sizes measured locally

| | Image | RAM after indexing a small repo |
|---|---|---|
| indexer | 1.71 GB (CPU-only torch, models baked in) | ~620 MB |
| assistant | 376 MB | ~470 MB |
| db | | ~50 MB |

## Not done yet

- Auth is one shared API key per client (`X-API-Key`), no user logins. Rate limits are in memory and reset on restart.
- A key used from a public browser page is visible to every visitor. The daily question cap is the real cost guard there.
- The server DB starts empty. Re-index the repos there, or restore a dump of the local DB.
- Re-indexing the same repo duplicates its rows (known bug in `index_repo`).
