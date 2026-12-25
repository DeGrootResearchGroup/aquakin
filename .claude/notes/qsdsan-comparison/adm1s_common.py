import random
from cases import *
K={'k_dis':('q_dis',.5),'k_hyd_ch':('q_ch_hyd',10.),'k_hyd_pr':('q_pr_hyd',10.),'k_hyd_li':('q_li_hyd',10.),'K_S_IN':('KS_IN',1e-4),'K_I_nh3':('KI_nh3',1.8e-3),'K_I_h2_fa':('KI_h2_fa',5e-6),'K_I_h2_c4':('KI_h2_c4',1e-5),'K_I_h2_pro':('KI_h2_pro',3.5e-6),'kLa':('kLa',200.),
 **{f'k_m_{g}':(f'k_{g}',v) for g,v in dict(su=30.,aa=50.,fa=6.,c4=20.,pro=13.,ac=8.,h2=35.).items()},**{f'K_S_{g}':(f'K_{g}',v) for g,v in dict(su=.5,aa=.3,fa=.4,c4=.2,pro=.1,ac=.15,h2=7e-6).items()},
 **{f'k_dec_{g}':(f'b_{g}',.02) for g in 'su aa fa c4 pro ac h2'.split()},**{f'Y_{g}':(f'Y_{g}',v) for g,v in dict(su=.1,aa=.08,fa=.06,c4=.06,pro=.04,ac=.05,h2=.06).items()}}
Ks=scaled(K,7); PH={'aa':(4.1,5.4),'ac':(5.95,7.1),'h2':(5.05,6.1)}
