#!/usr/bin/env bash
# Daily reset of the public demo data (see cleanup.sql). Run on the server by cron:
#   0 0 * * * /opt/rag/rag-indexer/deploy/cleanup.sh >> /var/log/rag-cleanup.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"

DB_USERNAME=$(grep '^DB_USERNAME=' .env | cut -d= -f2)

deleted=$(docker compose exec -T db \
  psql -U "$DB_USERNAME" -d rag_assistant -v ON_ERROR_STOP=1 --single-transaction -q -At -f - \
  < cleanup.sql)

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) cleanup done, deleted_repos=${deleted}"
