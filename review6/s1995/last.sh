export OMP_NUM_THREADS=1
for T in base pr; do for w in 0:20 20:40 40:60; do ROWS=$w PYTHONPATH=/tmp/claude-0/s/727799585507/scratchpad/s1995/$T timeout 240 python run.py h_abc6 86400 D $T || echo FAILED $T $w; done; done; echo DONE1
timeout 580 python emu.py 200 > out/emu.txt 2>&1; echo DONE2
