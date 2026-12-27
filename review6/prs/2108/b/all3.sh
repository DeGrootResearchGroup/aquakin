export JAX_ENABLE_COMPILATION_CACHE=false
while ! grep -q done 2108/b/hess_cb2.txt 2>/dev/null; do sleep 5; done
while read c d o l; do for t in cbbase cb2; do l0=$(cut -d' ' -f1 /proc/loadavg); T=1500 ./run.sh $t 2108/b/bench.py $c $d $o $l 2>&1 | tail -1 | cut -c1-260; echo "   load before/after $l0 $(cut -d' ' -f1 /proc/loadavg) of $(nproc) cores"; done; done <<X
bsm1 2 3 std
bsm1 2 5 std
bsm1 2 5 low
bsm2 1 3 std
bsm2 1 5 std
a2o 1 3 std
a2o 0.5 3 low
X
echo ALLDONE
