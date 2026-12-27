. /tmp/claude-0/s/258095737608/scratchpad/r6/prs/2116/env.sh; D=$S/r6/prs/ur4; cd $S/r6/prs/ur2
export PYTHONUNBUFFERED=1; for a in b1 a2 b2; do for v in $D/base $S/pr/ur4; do PYTHONPATH=$v timeout 1500 python nums.py $D/n_${a}_$(basename $v).json $a > $D/n_${a}_$(basename $v).txt 2>&1; done; done; echo done > $D/nq.done
