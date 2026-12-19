cd /workspace/kv
while ! grep -q "MODELS READY" prep.log; do sleep 3; done
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
python -u stage4.py; echo "EXIT CODE $?"
