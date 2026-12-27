S=/tmp/claude-0/s/258095737608/scratchpad; cd $S/r6/prs/zz
for f in $(ls $S/pr/zz/examples/*.py | grep -v "monte_carlo\|dgsm\|seasonal"); do n=$(basename $f .py); MPLBACKEND=Agg LIM=150 bash rn.sh zz $f > ex_$n.txt 2>&1; c=$?; echo "$n exit $c $(grep -E '^(ValueError|[A-Za-z.]*Error)' ex_$n.txt | tail -1 | cut -c1-200)"; done > exs.txt; echo done >> exs.txt
