export JAX_ENABLE_COMPILATION_CACHE=false
while read c d o l; do for t in cbbase cb; do T=1500 ./run.sh $t 2108/b/bench.py $c $d $o $l 2>&1 | tail -1 | cut -c1-500; done; done <<X
bsm1 2 3 std
bsm1 2 5 low
bsm2 1 5 std
bsm2 1 3 std
a2o 1 3 std
a2o 0.5 3 low
X
echo ALLDONE
