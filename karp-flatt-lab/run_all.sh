#!/bin/bash
# Runs the tasks sequentially and commits each raw log as soon as its task finishes.
set -euo pipefail
cd "$(dirname "$0")"
n=1
for script in task1_gil task2_ipc task3_shm task4_granularity; do
    python3 -u "$script.py"
    git add "logs/task$n.jsonl"
    git commit -q -m "Task $n: raw telemetry log ($(date +%F))"
    echo "=== committed task $n ==="
    n=$((n + 1))
done
set +e
python3 verify_lab.py | tee RESULTS.txt
git add RESULTS.txt
git commit -q -m "Verification output RESULTS.txt ($(date +%F))"
echo "=== ALL DONE ==="
