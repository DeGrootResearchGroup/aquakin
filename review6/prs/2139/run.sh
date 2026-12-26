S=/tmp/claude-0/s/258095737608/scratchpad; unset JAX_COMPILATION_CACHE_DIR
for c in "$@"; do for v in main5 2139; do PYTHONPATH=$S/pr/$v timeout 900 python timing.py $c 2>/dev/null | tail -1 >> T.txt || echo "$c $v FAILED/timeout" >> T.txt; done; done; echo end >> T.txt
