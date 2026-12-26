#!/bin/bash
# Reproduces the results (about 9 min). permit is frozen; --replace re-runs it on its snapshot.
source /opt/trial/activate; cd "$(dirname "$0")/works"
for s in steady sweep sweep-low candidates candidates-8C permit-run permit permit-blower cold-run cold-permit robust long-check blower-alpha; do
  echo "== $s"; aquakin study run studies/$s --replace || exit 1
done
sh ../show.sh studies/sweep; sh ../show.sh studies/sweep-low; cat studies/permit/results/compliance.csv studies/cold-permit/results/compliance.csv
