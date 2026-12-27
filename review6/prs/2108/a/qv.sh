. ../../2116/env.sh; export PYTHONPATH=$S/pr/cb
timeout 1500 python -u vo.py opts thickener headspace_digester > vo1 2>&1
timeout 500 python -u vo.py cont > vo2 2>&1
timeout 900 python -u vo.py plants sensor bsm1cl > vo3 2>&1
echo END >> vo3
