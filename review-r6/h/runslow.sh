#!/bin/bash
H=/tmp/claude-0/s/454775769116/scratchpad/h; . $H/env.sh; k=$1; shift; export TMPDIR=$H/works$k; mkdir -p $TMPDIR; cd $H/old
for n in "$@"; do timeout 1500 python -m pytest tests/$n.py -q --tb=short -p no:cacheprovider -m "slow and not heavy" --timeout 500 -rfE --basetemp=$TMPDIR/bt > $H/logs/slow__$(basename $n).tmp 2>&1; mv $H/logs/slow__$(basename $n).tmp $H/logs/slow__$(basename $n).log; done
