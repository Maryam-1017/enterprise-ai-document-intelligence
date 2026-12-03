#!/usr/bin/env bash
#
# Container entrypoint.
#
# The demo workspace is seeded during the image build, so this normally has
# nothing to do and the server binds immediately. The re-seed below is for
# the other case: a host with a persistent volume mounted over /data, where
# the baked database is hidden by an empty disk on first boot.
#
# Set SEED_DEMO=0 for a real deployment that should start empty.

set -euo pipefail

# app/config.py refuses to start in production without an explicit key, since
# a per-process key silently invalidates every token on restart. That guard is
# right, but a bare traceback in a deploy log does not say what to do - so the
# check happens here too, where it can.
if [ "${ENVIRONMENT:-production}" = "production" ] && [ -z "${SECRET_KEY:-}" ]; then
    cat >&2 <<'MESSAGE'
================================================================
 SECRET_KEY is not set, and the app refuses to run in production
 without one. It signs session tokens; a per-process key would
 sign everyone out on every restart.

 On Hugging Face: Settings -> Variables and secrets -> New secret
     Name:  SECRET_KEY
     Value: any long random string, for example

MESSAGE
    python -c "import secrets; print('           ' + secrets.token_urlsafe(48))" >&2
    echo "================================================================" >&2
    exit 1
fi

if [ "${SEED_DEMO:-1}" = "1" ] && [ ! -f /data/app.db ]; then
    echo "No database at /data/app.db - seeding the demo workspace."
    python -m scripts.seed_demo || echo "Seeding failed; starting with an empty workspace."
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-7860}"
