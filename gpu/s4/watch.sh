#!/bin/zsh
# copy results back every minute; when the run succeeds, fetch the retrained map and destroy the instance
cd "${0:A:h}"; ID=$(cat instance_id); T0=$(date +%s)
pull() { for f in run.log stage4.json; do ./ssh.sh "cat /workspace/kv/$f" > $f.tmp 2>/dev/null && [[ -s $f.tmp ]] && mv $f.tmp $f; done; }
while ! grep -q "EXIT CODE" run.log 2>/dev/null; do
  (( $(date +%s) - T0 > 6600 )) && { echo "TIME LIMIT"; break; }
  sleep 60; pull
done
pull
if grep -q "EXIT CODE" run.log && ! grep -q "EXIT CODE 0" run.log; then echo "CRASHED (machine still on)"; tail -25 run.log; exit 1; fi
R=/workspace/kv/fast_r512.pt; L=../maps/fast_r512.pt; SUM=$(./ssh.sh "sha256sum $R" | cut -d' ' -f1); SIZE=$(./ssh.sh "stat -c %s $R")
for i in {1..15}; do h=$(stat -f %z $L.part 2>/dev/null || echo 0); (( h >= SIZE )) && break; ./ssh.sh "tail -c +$((h+1)) $R" >> $L.part || sleep 3; done
[[ -n $SUM && $(shasum -a 256 $L.part | cut -d' ' -f1) == $SUM ]] && mv $L.part $L && echo "map VERIFIED" || echo "map NOT saved"
vastai destroy instance $ID -y; echo "instances left: $(vastai show instances --raw)"
grep -v "scored\|train step" run.log
