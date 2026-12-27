cd /tmp/claude-0/s/258095737608/scratchpad/r6/prs
for t in main 1964; do T=1700 ./run.sh $t 1964/dump.py 1964/$t.d.pkl d > 1964/$t.d.log 2>&1; done
K="cstr sbr ifas digester takacs mbr storage dosing primary_clarifier pi_controller splitter delay"
for t in main 1964; do T=1700 ./run.sh $t 1964/dump.py 1964/$t.h.pkl h $(cd /tmp/claude-0/s/258095737608/scratchpad/pr/main; PYTHONPATH=. python -c "from tests.one_unit_plants import CASES;print(*[k for k in '$K'.split() if k in CASES])") > 1964/$t.h.log 2>&1; done
for t in main 1964; do ./run.sh $t 1964/bsm.py 1964/$t.b.pkl bsm1 bsm2 > 1964/$t.b.log 2>&1; done
echo finished > 1964/done
