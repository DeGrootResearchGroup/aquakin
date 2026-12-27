# rerun on a new head: bash 2108/b/README.sh <tree>
for s in w1 w2 w3 some calm react; do echo "== $s"; ./run.sh $1 2108/b/$s.py 2>&1 | grep -v UserWarn | cut -c1-900; done
for m in unused used error plain2; do echo "== exit $m"; ./run.sh $1 2108/b/exit.py $m 2>&1 | grep -v UserWarn | cut -c1-300; done
echo "== study"; ./run.sh $1 2108/b/study.py 2>&1 | grep -v UserWarn | sed -n '/^late.out/,$p' | cut -c1-900
echo "== second"; ./run.sh $1 2108/b/second.py 2>&1 | grep -v UserWarn | cut -c1-300
