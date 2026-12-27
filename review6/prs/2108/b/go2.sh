S=/tmp/claude-0/s/258095737608/scratchpad; cd $S/r6/prs
bash 2108/b/README.sh cb2 > 2108/b/readme_cb2.txt 2>&1
for m in right broken; do ./run.sh cb2 2108/b/hess.py $m 2>&1 | grep -v UserWarn | cut -c1-300; done > 2108/b/hess_cb2.txt
echo done >> 2108/b/hess_cb2.txt
