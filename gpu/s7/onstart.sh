eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
mkdir -p /workspace/kv; [ -n "$CONTAINER_ID" ] && [ -n "$CONTAINER_API_KEY" ] && echo "self-destroy armed (3h15m)" > /workspace/kv/armed
nohup bash -c "sleep 11700; curl -s -X DELETE -H 'Authorization: Bearer $CONTAINER_API_KEY' https://console.vast.ai/api/v0/instances/$CONTAINER_ID/" >/dev/null 2>&1 &
