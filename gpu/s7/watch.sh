#!/bin/zsh
# copy results back every minute, then destroy the instance (on a crash it stays on for a fix; the 3h15m boot timer still applies)
cd "${0:A:h}"; ID=$(cat instance_id); T0=$(date +%s)
pull() { for f in run.log stage8.json; do ./ssh.sh "cat /workspace/kv/$f" > $f.tmp 2>/dev/null && [[ -s $f.tmp ]] && mv $f.tmp $f; done; }
while ! grep -q "EXIT CODE" run.log 2>/dev/null; do (( $(date +%s) - T0 > 11400 )) && { echo "TIME LIMIT"; break; }; sleep 60; pull; done
pull
if grep -q "EXIT CODE [1-9]" run.log; then echo "CRASHED (machine still on)"; tail -25 run.log; exit 1; fi
vastai destroy instance $ID -y; echo "instances left: $(vastai show instances --raw)"; grep -v -i "scored\|warning\|loading" run.log
