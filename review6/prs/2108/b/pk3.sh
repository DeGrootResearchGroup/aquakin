while ! grep -q ALLDONE 2108/b/pk2.txt; do sleep 3; done
export JAX_ENABLE_COMPILATION_CACHE=false
for t in cbbase cb2; do l=$(cut -d' ' -f1 /proc/loadavg); bash 2108/b/watch.sh 7 $t 2108/b/bench.py bsm2 1 3 std | cut -c1-240; echo "   load $l to $(cut -d' ' -f1 /proc/loadavg)"; done
unset JAX_ENABLE_COMPILATION_CACHE; for t in cbbase cb2; do bash 2108/b/watch.sh 7 $t 2108/b/first.py; done
echo ALLDONE
