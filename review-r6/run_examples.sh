#!/bin/bash
# Run the slow docs pages, then every example script, one process at a time.
S=/tmp/claude-0/s/454775769116/scratchpad; . $S/a/env.sh; export MPLBACKEND=Agg
cd /home/user/aquakin
t=$SECONDS; timeout 3000 python -m pytest docs README.md -m slow -q -p no:cacheprovider > $S/ex/out/docs_slow.log 2>&1; echo "docs_slow rc=$? $((SECONDS-t))s" >> $S/ex/summary.txt
cd $S/ex/examples
for f in *.py; do t=$SECONDS; timeout 900 python $f > $S/ex/out/${f%.py}.out 2> $S/ex/out/${f%.py}.err; echo "$f rc=$? $((SECONDS-t))s" >> $S/ex/summary.txt; done
echo ALLDONE >> $S/ex/summary.txt
