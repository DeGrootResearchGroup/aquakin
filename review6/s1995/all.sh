export OMP_NUM_THREADS=1
r(){ PYTHONPATH=/tmp/claude-0/s/727799585507/scratchpad/s1995/$1 AQ_STEP=$6 timeout 118 python run.py $2 $3 $4 $5 || echo "FAILED $*"; }
for c in 1 86400; do for p in f_issue c_monod3 e_abc3 e_abc4 b_decay_ic d_reversible3 h_abc6 a_abc2; do for T in base pr; do
 [ -s out/${p}_${c}_D_$T.jsonl ] || r $T $p $c D $T; done; done; done
for T in base pr; do r $T a_abc2 1 E $T; done
for p in a_abc2 f_issue c_monod3 e_abc3 e_abc4 d_reversible3 h_abc6 b_decay_ic; do for d in 0.1 0.3; do r fix $p 1 D step$d $d; done; done
