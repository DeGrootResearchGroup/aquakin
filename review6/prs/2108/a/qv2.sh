. ../../2116/env.sh; export PYTHONPATH=$S/pr/cb; free -m | sed -n 2p >> mem
timeout 700 python -u vo.py storm > vo4 2>&1; timeout 300 python -u vo.py cont > vo2 2>&1; timeout 1200 python -u vo.py opts thickener > vo5 2>&1; timeout 700 python -u vo.py plants bsm1cl sensor pi_controller storage > vo3 2>&1; echo END >> vo3
