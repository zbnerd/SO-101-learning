#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && $2 != --follow ) ]]; then
    echo 'Usage: scripts/logs.sh owner/notebook[/version] [--follow]' >&2
    exit 2
fi
exec kaggle kernels logs "$@"
