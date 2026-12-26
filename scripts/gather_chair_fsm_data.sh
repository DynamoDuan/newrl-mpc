#!/usr/bin/env bash
# Collect N successful chair-drag demonstrations with the scripted chair FSM.
#
# Usage:
#   scripts/gather_chair_fsm_data.sh [COUNT] [extra chair_fsm.py options...]
#
# Environment overrides:
#   OUT=recordings/chair_fsm_5  NUM_ENVS=16  STEPS=1500  SEED=0  VIEWER=none
#
# Trajectories are written to $OUT/seed$SEED/trajectories.pt. The run repeats
# batches until COUNT successful trials have been collected, and keeps only
# those successful trajectories in the merged shard.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

count="${1:-5}"
if [[ $# -gt 0 ]]; then
    shift
fi
if ! [[ "$count" =~ ^[1-9][0-9]*$ ]]; then
    echo "COUNT must be a positive integer, got: $count" >&2
    exit 2
fi

out="${OUT:-$repo_root/recordings/chair_fsm_${count}}"
num_envs="${NUM_ENVS:-16}"
steps="${STEPS:-1500}"
seed="${SEED:-0}"
viewer="${VIEWER:-none}"

python_bin="${PYTHON:-$repo_root/.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3)"
fi

PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$python_bin" "$repo_root/scripts/chair_fsm.py" \
    --num-envs "$num_envs" \
    --steps "$steps" \
    --seed "$seed" \
    --viewer "$viewer" \
    --save-trajectories \
    --total-success "$count" \
    --out "$out" \
    "$@"

echo
echo "Collected $count successful chair FSM trajectories:"
echo "  $out/seed$seed/trajectories.pt"
