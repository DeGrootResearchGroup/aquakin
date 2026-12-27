S=/tmp/claude-0/s/258095737608/scratchpad
export JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 TREE=$1
cd $S/r6/prs/1964c; PYTHONPATH=$S/pr/$1:.:$S/r6/prs/1964b PYTHONDONTWRITEBYTECODE=1 timeout ${LIM:-900} python -W ignore "${@:2}"
