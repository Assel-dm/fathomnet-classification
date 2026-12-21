#!/usr/bin/env bash

# Usage:
# bash launch_original.sh /absolute/path/to/venv/bin/python [pid_to_wait_for]

set -euo pipefail
export FGVC_TREE=original

python_bin="${1:?Usage: bash launch_original.sh /path/to/venv/bin/python [pid_to_wait_for]}"
wait_pid="${2:-}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -n "$wait_pid" ]]; then
    if [[ ! "$wait_pid" =~ ^[1-9][0-9]*$ ]]; then
        printf 'Invalid PID: %s\n' "$wait_pid" >&2
        exit 2
    fi

    printf \
        'Waiting for process %s before starting original-tree campaign.\n' \
        "$wait_pid"

    while kill -0 "$wait_pid" 2>/dev/null; do
        sleep 30
    done
fi

"$python_bin" check_original_hierarchy.py

mkdir -p logs

log_path="logs/original_$(date +%Y%m%d_%H%M%S).log"

printf 'Launching campaign. Log: %s\n' "$log_path"

"$python_bin" -u main.py 2>&1 | tee "$log_path"
