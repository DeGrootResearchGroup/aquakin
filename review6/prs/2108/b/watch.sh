# watch.sh LIMIT_GB tree script args: runs once 9 GB are available, stops its own process past the limit
S=/tmp/claude-0/s/258095737608/scratchpad; cd $S/r6/prs; L=$1; T=$2; shift 2
avail(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
until [ $(avail) -ge ${NEED:-9} ]; do sleep 5; done
export PYTHONPATH=$S/pr/$T JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
python -W ignore "$@" & P=$!; M=0
while kill -0 $P 2>/dev/null; do r=$(awk '/VmRSS/{print $2}' /proc/$P/status 2>/dev/null); r=${r:-0}; [ $r -gt $M ] && M=$r; if [ $r -gt $((L*1000000)) ] || [ $(avail) -lt 2 ]; then echo "STOPPED $T $* at $((r/1000)) MB, available $(avail) GB"; kill -9 $P; fi; sleep .5; done; echo "   watched peak $((M/1000)) MB"
