S=/tmp/claude-0/s/258095737608/scratchpad
export JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
cd $S/r6/prs/2144b; PYTHONPATH=$S/pr/$1:.:$S/r6/prs/lib timeout ${T:-1800} python "${@:2}" 2>&1 | grep --line-buffered -v "x64\|<string>"
