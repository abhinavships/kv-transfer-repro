cd /workspace/kv
python -m pip install -q --break-system-packages "transformers==5.23.0" accelerate numpy 2>&1 | grep -i "no matching\|failed"
HF_HUB_DISABLE_PROGRESS_BARS=1 python -c "
from huggingface_hub import snapshot_download as d
for m in ('Qwen/Qwen3-1.7B','Qwen/Qwen3-14B'): d(m, allow_patterns=['*.json','*.safetensors','*.txt'])
print('MODELS READY')"
