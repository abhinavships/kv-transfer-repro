#!/bin/zsh
# resumable download of the trained map, verified by sha256
cd "${0:A:h}/.."; R=/workspace/kv/trained_half.pt; L=maps/trained_1.7B_to_14B_k12_fp16.pt; SIZE=2013661037
[[ -s maps/sha256 ]] || s2/ssh.sh "sha256sum $R" | cut -d' ' -f1 > maps/sha256
for try in {1..30}; do
  have=$(stat -f %z $L.part 2>/dev/null || echo 0); (( have >= SIZE )) && break
  s2/ssh.sh "tail -c +$((have+1)) $R" >> $L.part || sleep 5
done
[[ $(shasum -a 256 $L.part | cut -d' ' -f1) == $(cat maps/sha256) ]] && mv $L.part $L && echo "VERIFIED $L" || { echo "CHECKSUM MISMATCH"; exit 1; }
