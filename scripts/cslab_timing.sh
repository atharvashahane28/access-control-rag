#!/bin/bash
# Slurm job: time all strategies in one session on one CPU node (see src/timing.py).
#
#   sbatch --exclusive -o <log folder>/%x-%j.log scripts/cslab_timing.sh <repo path on the node> <session>
#
# --exclusive reserves the whole node, so other jobs cannot disturb the timings.
# Give the repo path as compute nodes see it. The repo needs its .venv and data/ folders.
# Extra arguments go to src.timing, for example --rounds 1 for a trial.
#SBATCH --job-name=timing
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: cslab_timing.sh <repo path> <session> [src.timing options]" >&2
    exit 1
fi
cd "$1"
session=$2
shift 2

uptime
.venv/bin/python -u -m src.timing --session "$session" "$@"
uptime
.venv/bin/python -m src.timing --session "$session" --report
