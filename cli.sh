#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "${DIR}/.venv/bin/python" ]; then
    exec "${DIR}/.venv/bin/python" "${DIR}/scripts/cli.py" "$@"
fi
exec python3 "${DIR}/scripts/cli.py" "$@"
