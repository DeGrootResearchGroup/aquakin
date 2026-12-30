cd /tmp/claude-0/s/258095737608/scratchpad/r6/prs
T=1500 bash run.sh $1 2270/a.py "$2" $3 2>&1 | grep -v "x64\|<string>" >> 2270/o_$1.txt
