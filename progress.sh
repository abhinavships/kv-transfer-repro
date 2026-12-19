#!/bin/zsh
# Live tracker: ./progress.sh (refreshes every 5s, Ctrl-C to quit) or ./progress.sh once
cd "${0:A:h}"
show() {
  local J=round2 LOG=data/round2.log
  [[ -s data/bench_smoke.log ]] && pgrep -f "Python -u bench.py --smoke" >/dev/null && J=bench LOG=data/bench_smoke.log
  [[ -s data/bench.log ]] && J=bench LOG=data/bench.log
  local t=$(ps -eo etime,command | grep "Python -u $J.py" | grep -v grep | awk '{print $1; exit}')
  echo "$J.py  $(date +%H:%M:%S)"
  if [[ -n $t ]]; then echo "status: RUNNING for $t"; elif grep -q "ALL DONE" $LOG; then echo "status: FINISHED"; else echo "status: STOPPED before finishing (see $LOG)"; fi
  echo "now: $(grep -v Fetching $LOG | tail -1)"; echo
  grep -v -E "Fetching|^scored|^late calib|^docs avail" $LOG
}
if [[ $1 == once ]]; then show; else while true; do clear; show; sleep 5; done; fi
