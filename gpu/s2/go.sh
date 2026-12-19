cd /workspace/kv
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
[ -n "$CONTAINER_ID" ] && [ -n "$CONTAINER_API_KEY" ] && echo "self-destroy armed (2h40m)" || echo "SELF-DESTROY NOT ARMED"
nohup bash -c "sleep 9600; curl -s -X DELETE -H 'Authorization: Bearer $CONTAINER_API_KEY' https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" >/dev/null 2>&1 &
python -m pip install -q --break-system-packages "transformers==5.23.0" accelerate numpy 2>&1 | grep -i "no matching\|failed"
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
python -u stage2.py; echo "EXIT CODE $?"
