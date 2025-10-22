#!/usr/bin/env bash
set -eou pipefail

# run migrations
alembic upgrade head

# start app
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
