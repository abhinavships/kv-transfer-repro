#!/bin/zsh
# copy stage 4 and 5 results back every minute, then destroy the instance (a stage 5 crash keeps it on; the boot timer still applies)
cd "${0:A:h}"; ID=$(cat instance_id); T0=$(date +%s)
pull() { for f in run.log stage4.json run5.log stage5.json run6.log ablate.json; do ./ssh.sh "cat /workspace/kv/$f" > $f.tmp 2>/dev/null && [[ -s $f.tmp ]] && mv $f.tmp $f; done; }
while ! grep -q "S6EXIT" run6.log 2>/dev/null; do
  (( $(date +%s) - T0 > 3500 )) && { echo "TIME LIMIT"; break; }
  sleep 45; pull
done
pull
if grep -q "S6EXIT [1-9]" run6.log; then echo "ABLATION CRASHED (machine still on)"; tail -20 run6.log; exit 1; fi
vastai destroy instance $ID -y; echo "instances left: $(vastai show instances --raw)"
sed -n '/PART 4/,$p' run.log; grep -v -i "scored\|warning\|loading" run5.log
grep -v -i "warning\|loading" run6.log
