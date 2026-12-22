cd /workspace/kv
while ! grep -q "MuSiQue 8K n=" run.log; do sleep 1; done
pkill -f "bash go.sh"; sleep 0.3; pkill -f "stage9.py"; sleep 4
mv stage9_new.py stage9.py; echo "SWITCHED to the resumable script" >> run.log
nohup bash go.sh >> run.log 2>&1 &
