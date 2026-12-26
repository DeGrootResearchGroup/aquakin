s=$1; shift
PYTHONPATH=$PWD/pkg060 timeout 250 python $s "$@" > ${s%.py}_old.txt 2>&1
timeout 250 python $s "$@" > ${s%.py}_new.txt 2>&1
