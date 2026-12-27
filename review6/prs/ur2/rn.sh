S=/tmp/claude-0/s/258095737608/scratchpad
export JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
D=$S/pr/$1; [ $1 = v060 ] && D=$S/r6/v060; PYTHONPATH=$D:.:$S/r6/prs/lib timeout 900 python "${@:2}"
