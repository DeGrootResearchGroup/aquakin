#!/bin/bash
S=/tmp/claude-0/s/454775769116/scratchpad; . $S/a/env.sh; cd $S/zg
PYTHONPATH=$S/up timeout 900 python -W ignore cases_gas.py > cases_gas.txt 2>&1
until grep -qE "(passed|failed|error).* in [0-9.]+s" $S/gas_tests.log; do sleep 5; done
cd $S/up; export PYTHONPATH=$S/up:$S/zg ZG_LOG=$S/zg/log.jsonl; rm -f $ZG_LOG
timeout 5000 python -m pytest $(cat $S/zg/files.txt) -p zgplugin -n 3 --dist loadfile -m "not slow and not validation and not heavy" -q -p no:cacheprovider > $S/zg/tests.log 2>&1
tail -3 $S/zg/tests.log
