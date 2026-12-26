import numpy as np, csv
from scipy.integrate import solve_ivp
rng=np.random.default_rng(7)
# ASM1 processes 1 and 4,7 aerobic, SO held: independent of aquakin. truth
muH,KS,YH,bH,fP,kh,KX,KO=3.4,9.0,0.62,0.55,0.08,3.0,0.03,0.2
SO=7.0
def f(t,y):
    S,Xs,X=y; o=SO/(KO+SO)
    g=muH*S/(KS+S)*o*X; h=kh*(Xs/X)/(KX+Xs/X)*o*X; b=bH*X
    return [-g/YH+h,(1-fP)*b-h,g-b]
y0=[62.,30.,310.]
t=np.arange(0,121,3)/1440
s=solve_ivp(f,(0,t[-1]),y0,method='LSODA',t_eval=t,rtol=1e-10,atol=1e-10)
S,Xs,X=s.y
our=(1-YH)/YH*muH*S/(KS+S)*SO/(KO+SO)*X/24
n=our+rng.normal(0,0.6,t.size)
with open('/opt/trial/users/02_respirometry/our_acetate.csv','w') as fh:
    w=csv.writer(fh); w.writerow(['time_min','OUR_mg_per_L_h'])
    for a,b in zip(t*1440,n): w.writerow([round(a,1),round(max(b,0),2)])
print(np.c_[t*1440,our,n][::4])
# digester weekly
rows=[]
for k in range(16):
    q=125+rng.normal(0,6); ts=4.0+rng.normal(0,.15); vs=75+rng.normal(0,1)
    vsl=q*ts*10*vs/100
    gas=vsl*0.50*0.97*1.0+rng.normal(0,60)
    rows.append([f'2026-{8+k//4:02d}-{1+7*(k%4):02d}',round(q),round(ts,2),round(vs,1),round(35+rng.normal(0,.3),1),round(7.15+rng.normal(0,.05),2),round(190+rng.normal(0,25)),round(3900+rng.normal(0,120)),round(1020+rng.normal(0,40)),round(gas),round(62+rng.normal(0,.8),1)])
with open('/opt/trial/users/03_digester/weekly_lab.csv','w') as fh:
    w=csv.writer(fh); w.writerow(['week_of','feed_m3_per_d','feed_TS_pct','feed_VS_pct_of_TS','digester_temp_C','digester_pH','digester_VFA_mg_per_L_as_acetic','digester_alkalinity_mg_per_L_as_CaCO3','digester_ammonia_mgN_per_L','biogas_Nm3_per_d','biogas_CH4_pct']); w.writerows(rows)
