. ../../2116/env.sh; export PYTHONPATH=$S/pr/cb; rm -f w?
timeout 500 python -u vo.py storm > w1 2>&1; timeout 900 python -u vo.py opts thickener > w2 2>&1; timeout 700 python -u vo.py one headspace_digester clarifier > w3 2>&1; timeout 1500 python -u timeit.py bsm1 > w4 2>&1; timeout 900 python -u vo.py plants a2o > w5 2>&1; echo END >> w5
