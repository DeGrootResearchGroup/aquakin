#!/bin/bash
# All problems on another source tree, then the table against main and the PR as pushed:
#     bash rerun.sh /path/to/tree TAG          (about 25 min, one process; the tree's path must be absolute)
# The records of main (base) and of the PR (pr) are in out/ and are not run again.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 PYTHONPATH="$1"; T=$2
r(){ timeout 600 python run.py $1 $2 $3 $T || echo "FAILED $*"; }
for p in a_abc2 b_decay_ic c_monod3 d_reversible3 f_issue e_abc4 e_abc3; do for c in 1 86400; do r $p $c D; done; done
for c in 1 86400; do for w in 0:20 20:40 40:60; do ROWS=$w r h_abc6 $c D; done; done
r a_abc2 1 E
export ENS=1; for p in a_abc2 f_issue c_monod3 e_abc3; do r $p 1 D; done
python table.py base,pr,$T 1,86400
