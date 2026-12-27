for n in 6 13; do for t in cbbase cb2; do bash 2108/b/watch.sh 7 $t 2108/b/peak2.py $n col; done; done
export JAX_ENABLE_COMPILATION_CACHE=false
for a in "bsm1 2 3 std" "bsm1 2 5 std" "bsm1 2 5 low"; do for t in cbbase cb2; do l=$(cut -d' ' -f1 /proc/loadavg); bash 2108/b/watch.sh 7 $t 2108/b/bench.py $a | cut -c1-240; echo "   load $l to $(cut -d' ' -f1 /proc/loadavg)"; done; done
echo ALLDONE
