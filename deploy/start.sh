#!/bin/sh
# Container entrypoint. RUN_MIGRATIONS=true applies migrations first. EMBEDDED_WORKER=true
# (read by the app) also runs one worker inside the API process.
set -e
if [ "${RUN_MIGRATIONS:-false}" = "true" ]; then alembic upgrade head; fi
# No access log: it would record client IP addresses (personal data). Run ids and status codes
# are visible in the database and /metrics; the host's edge keeps its own request logs.
exec uvicorn dap.api.main:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}" \
  --no-access-log --timeout-keep-alive 5
