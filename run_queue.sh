#!/bin/zsh
# waits for round 2, smoke-tests the benchmark suite, then runs it in full
cd "${0:A:h}"
while pgrep -f "Python -u round2.py" >/dev/null; do sleep 10; done
.venv/bin/python -u bench.py --smoke > data/bench_smoke.log 2>&1 || { echo "SMOKE FAILED"; tail -15 data/bench_smoke.log; exit 1; }
.venv/bin/python -u bench.py > data/bench.log 2>&1 || { echo "BENCH FAILED"; tail -15 data/bench.log; exit 1; }
grep -v -E "Fetching|^scored" data/bench.log
