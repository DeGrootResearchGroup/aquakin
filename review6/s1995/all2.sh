export OMP_NUM_THREADS=1
while pgrep -f "bash all.sh" >/dev/null; do sleep 2; done
r(){ PYTHONPATH=/tmp/claude-0/s/727799585507/scratchpad/s1995/$1 AQ_STEP=$6 timeout 240 python run.py $2 $3 $4 $5 || echo "FAILED $*"; }
rm -f out/b_decay_ic*; for T in base pr; do for c in 1 86400; do r $T b_decay_ic $c D $T; done; done
for d in 0.1 0.3; do r fix b_decay_ic 1 D step$d $d; done
r pr e_abc4 86400 D pr
export ENS=1; for p in a_abc2 f_issue c_monod3 e_abc3; do timeout 118 python ensref.py $p
r base $p 1 D base; r base $p 86400 D base; r pr $p 1 D pr; r fix $p 1 D step0.1 0.1; r fix $p 1 D step0.3 0.3; done; echo DONE
