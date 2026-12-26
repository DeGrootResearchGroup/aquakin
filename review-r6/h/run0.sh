#!/bin/bash
H=/tmp/claude-0/s/454775769116/scratchpad/h
. $H/env.sh
export TMPDIR=$H/work0; mkdir -p $TMPDIR/bt0
cd $H/old
python -c "import tests.conftest,aquakin,aquakin_ui,tests;print(aquakin.__file__,aquakin_ui.__file__,tests.__file__)" > $H/logs/00_where.txt 2>&1
while read f; do
  n=$(echo $f | sed 's#tests/##;s#/#__#;s#[.]py$##')
  [ -f $H/logs/$n.log ] && continue
  timeout 900 python -m pytest $f -q --tb=short -p no:cacheprovider -m "not slow and not validation and not heavy" --timeout 250 -rfE --basetemp=$H/work0/bt > $H/logs/$n.tmp 2>&1
  mv $H/logs/$n.tmp $H/logs/$n.log
done < ${1:-$H/files.txt}
echo done >> $H/logs/ALLDONE
