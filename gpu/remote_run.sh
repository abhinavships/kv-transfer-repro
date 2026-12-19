#!/bin/bash
# runs on the rented machine; destroys the instance itself after 6h whatever happens
cd /workspace/kv
source /etc/environment 2>/dev/null; eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
[ -n "$CONTAINER_ID" ] && [ -n "$CONTAINER_API_KEY" ] && echo "self-destroy armed" || echo "SELF-DESTROY NOT ARMED"
nohup bash -c "sleep 21600; curl -s -X DELETE -H 'Authorization: Bearer $CONTAINER_API_KEY' https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" >/dev/null 2>&1 &
pip install -q "transformers==5.23.0" accelerate numpy 2>&1 | tail -2
python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), torch.cuda.is_available())"
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
python -u kv14b.py; echo "EXIT CODE $?"
