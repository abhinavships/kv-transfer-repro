#!/bin/zsh
# copies results back every minute; destroys the instance when the run ends or after 6h
cd "${0:A:h}"; ID=$(cat instance_id); T0=$(date +%s); why=
pull() { ./ssh.sh "cat /workspace/kv/run.log" > run.tmp 2>/dev/null && [[ -s run.tmp ]] && mv run.tmp run.log; ./ssh.sh "cat /workspace/kv/stage2.json" > res.tmp 2>/dev/null && [[ -s res.tmp ]] && mv res.tmp stage2.json; }
while true; do
  pull
  if grep -q "EXIT CODE" run.log 2>/dev/null; then why="run ended: $(grep 'EXIT CODE' run.log)"; break; fi
  if (( $(date +%s) - T0 > 6000 )); then why="2h40m limit"; break; fi
  sleep 60
done
pull
# a crash keeps the machine 20 min so the fix can reuse the downloaded models and fitted maps
if ! grep -q "EXIT CODE 0" run.log && [[ $why != "2h40m limit" ]]; then echo "CRASHED"; tail -25 run.log; touch crashed; exit 1; fi
for i in {1..150}; do ./ssh.sh "cat /workspace/kv/run3.log" > run3.log 2>/dev/null; grep -q S3EXIT run3.log && break; sleep 10; done
./ssh.sh "cat /workspace/kv/stage3.json" > stage3.json 2>/dev/null; grep -v -i "warning\|scored" run3.log
for i in {1..240}; do grep -q -E 'VERIFIED|MISMATCH' ../maps/fetch.log && break; sleep 10; done; echo "map: $(cat ../maps/fetch.log)"
vastai destroy instance $ID -y; echo "$why; instance destroyed"; vastai show instances --raw | python3 -I -c "import json,sys; print('instances still running:', len(json.load(sys.stdin)))"
grep -v "scored\|calib" run.log
