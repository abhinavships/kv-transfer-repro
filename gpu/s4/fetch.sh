#!/bin/zsh
# resumable, checksummed download of the retrained map
cd "${0:A:h}"; R=/workspace/kv/fast_r512.pt; L=../maps/fast_r512.pt
SUM=$(./ssh.sh "sha256sum $R" | cut -d' ' -f1); SIZE=$(./ssh.sh "stat -c %s $R"); [[ -n $SUM && -n $SIZE ]] || { echo "MISMATCH no remote file"; exit 1; }
for i in {1..40}; do h=$(stat -f %z $L.part 2>/dev/null || echo 0); (( h >= SIZE )) && break; ./ssh.sh "tail -c +$((h+1)) $R" >> $L.part || sleep 3; done
[[ $(shasum -a 256 $L.part | cut -d' ' -f1) == $SUM ]] && mv $L.part $L && echo VERIFIED || echo MISMATCH
