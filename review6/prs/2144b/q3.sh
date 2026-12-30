cd /tmp/claude-0/s/258095737608/scratchpad/r6/prs/2144b
T=3000 bash rn.sh p2144 acc.py > acc.txt; for w in bsm1 bsm2 a2o n2o; do bash rn.sh p2144 pl3.py $w > pl3_$w.txt; done; echo done > q3done
