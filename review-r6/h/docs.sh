#!/bin/bash
H=/tmp/claude-0/s/454775769116/scratchpad/h; . $H/env.sh; export TMPDIR=$H/work MPLBACKEND=Agg; cd $H/old
for p in README.md $(python -I - <<'P'
import re
s=open('conftest.py').read()
print(' '.join(re.findall(r'"(docs/[\w/]+\.md)"',s.split('SLOW_PAGES')[0])))
P
); do n=doc__$(basename $p .md); [ -f $H/logs/$n.log ] && continue
timeout 1500 python -m pytest $p -q --tb=short -p no:cacheprovider --timeout 600 --basetemp=$H/work/bt > $H/logs/$n.tmp 2>&1; mv $H/logs/$n.tmp $H/logs/$n.log; done
/tmp/claude-0/s/454775769116/scratchpad/h/ex.sh; exec /tmp/claude-0/s/454775769116/scratchpad/h/run.sh
