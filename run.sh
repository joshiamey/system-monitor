#!/usr/bin/env bash
# Launch the dashboard using the project virtual environment.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
    ./.venv/bin/pip install --quiet -r requirements.txt
fi

exec ./.venv/bin/python server.py