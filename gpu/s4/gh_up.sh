#!/bin/zsh
cd "${0:A:h}"; t=$(date +%s)
for i in 1 2 3 4; do gh release upload maps-v1 ../maps/factors_r512.pt --clobber --repo abhinavships/kv-transfer-repro && { echo "GH UPLOADED in $(($(date +%s)-t))s"; break; }; sleep 3; done
