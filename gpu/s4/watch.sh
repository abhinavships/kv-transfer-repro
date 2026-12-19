#!/bin/zsh
# copy stage 4 and 5 results back every minute, then destroy the instance (a stage 5 crash keeps it on; the boot timer still applies)
cd "${0:A:h}"; ID=$(cat instance_id); T0=$(date +%s)
pull() { for f in run.log stage4.json run5.log stage5.json; do ./ssh.sh "cat /workspace/kv/$f" > $f.tmp 2>/dev/null && [[ -s $f.tmp ]] && mv $f.tmp $f; done; }
while ! grep -q "S5EXIT" run5.log 2>/dev/null; do
  (( $(date +%s) - T0 > 3500 )) && { echo "TIME LIMIT"; break; }
  sleep 45; pull
done
pull
if grep -q "S5EXIT [1-9]" run5.log; then echo "STAGE 5 CRASHED (machine still on)"; tail -20 run5.log; exit 1; fi
vastai destroy instance $ID -y; echo "instances left: $(vastai show instances --raw)"
sed -n '/PART 4/,$p' run.log; grep -v -i "scored\|warning\|loading" run5.log
