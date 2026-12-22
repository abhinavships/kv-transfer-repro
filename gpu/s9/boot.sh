#!/bin/zsh
# boot.sh <instance id> <max tries of 8s>: wait for ssh, write ssh.sh
cd "${0:A:h}"; ID=$1
for i in {1..$2}; do
  vastai show instance $ID --raw 2>/dev/null | python3 -I -c "
import json,sys
o=json.load(sys.stdin); p=(o.get('ports') or {}).get('22/tcp'); print(o.get('actual_status'), (o.get('public_ipaddr') or '-').strip(), p[0]['HostPort'] if p else '-', (o.get('status_msg') or '').replace('\n',' ')[-60:])" > st.tmp
  read S IP PORT REST < st.tmp
  if [[ $S == running && $PORT != - ]]; then
    sed -e "s/-p [0-9]*/-p $PORT/" -e "s/root@[0-9.]*/root@$IP/" ../s2/ssh.sh > ssh.sh; chmod +x ssh.sh
    for j in {1..12}; do ./ssh.sh 'cat /workspace/kv/armed; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader' 2>/dev/null && echo $ID > instance_id && exit 0; sleep 5; done
  fi
  sleep 8
done
echo "NOT READY: $S $REST"; exit 1
