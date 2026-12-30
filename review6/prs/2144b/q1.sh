cd /tmp/claude-0/s/258095737608/scratchpad/r6/prs/2144b
for g in react small four sbr bsm1; do bash rn.sh b2144 off.py base $g > off_base_$g.txt; bash rn.sh p2144 off.py new $g > off_new_$g.txt; done; python offcmp.py react small four sbr bsm1 > offcmp.txt 2>&1; echo done >> offcmp.txt
