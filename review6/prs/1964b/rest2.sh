S=/tmp/claude-0/s/258095737608/scratchpad; cd $S/r6/prs
export JAX_COMPILATION_CACHE_DIR=$S/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
while pgrep -f "1964/dump.py 1964b/base_d.pkl" >/dev/null; do sleep 3; done
export PYTHONPATH=$S/pr/1964b
timeout 1500 python 1964b/groups.py > 1964b/groups.txt 2>&1
K=$(python -W ignore -c "from tests.one_unit_plants import CASES;print(*sorted(CASES))" 2>/dev/null)
for t in base new; do [ $t = new ] && export PYTHONPATH=$S/pr/1964b || export PYTHONPATH=$S/r6/prs/1964b/base; for k in $K; do timeout 1200 python 1964/dump.py 1964b/${t}_d.pkl d $k >> 1964b/${t}_d2.log 2>&1; done; done
export PYTHONPATH=$S/pr/1964b
for k in $K; do timeout 2400 python ../compile/every_setting.py d $k > 1964b/ev_$k.txt 2>&1; done
echo finished > 1964b/done
