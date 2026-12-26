while pgrep -f "^bash fix.sh" >/dev/null; do sleep 2; done
. ../env.sh
on 2139 starts.py > st_2139.txt 2>&1; on main5 starts.py > st_main5.txt 2>&1
on main5 pert.py 15 w3 150 > m5_w3.txt 2>&1
for t in 2139 main5; do on $t pert2.py 8 late_D,late1_D,base_D,one_base,nodose_D > p2a_$t.txt 2>&1; done
for t in 2139 main5; do on $t pert2.py 8 pool_D,A0,A1,E0,modE0 > p2b_$t.txt 2>&1; done
for t in 2139 main5; do on $t pert2.py 8 pool_E,modE1,base_A > p2c_$t.txt 2>&1; done
