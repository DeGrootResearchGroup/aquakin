S=/tmp/claude-0/s/258095737608/scratchpad; cd $S/r6/prs
export JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
r(){ P=$1; shift; PYTHONPATH=$P timeout 3000 python "$@"; }
r $S/pr/1964b 1964/bsm.py 1964b/new_b2.pkl bsm2 > 1964b/new_b2.log 2>&1
r $S/r6/prs/1964b/base 1964/bsm.py 1964b/base_b2.pkl bsm2 > 1964b/base_b2.log 2>&1
r $S/pr/1964b 1964/dump.py 1964b/new_d.pkl d > 1964b/new_d.log 2>&1
r $S/r6/prs/1964b/base 1964/dump.py 1964b/base_d.pkl d > 1964b/base_d.log 2>&1
echo finished >> 1964b/new_d.log
