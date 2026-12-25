"""Common states and constants (aquakin names -> QSDsan names), shared by both environments."""
import random
# ---- ASM1
SP1={'SI':'S_I','SS':'S_S','XI':'X_I','XS':'X_S','XB_H':'X_BH','XB_A':'X_BA','XP':'X_P','SO':'S_O','SNO':'S_NO','SNH':'S_NH','SND':'S_ND','XND':'X_ND','SALK':'S_ALK'}
P1={'Y_A':('Y_A',.24),'Y_H':('Y_H',.67),'f_P':('f_P',.08),'i_XB':('i_XB',.08),'i_XP':('i_XP',.06),'muH':('mu_H',4.),'KS':('K_S',10.),'KOH':('K_O_H',.2),'KNO':('K_NO',.5),'bH':('b_H',.3),'etag':('eta_g',.8),'etah':('eta_h',.8),'kh':('k_h',3.),'KX':('K_X',.1),'muA':('mu_A',.5),'KNH_A':('K_NH',1.),'bA':('b_A',.05),'KOA':('K_O_A',.4),'ka':('k_a',.05)}
S1=[dict(SI=30,SS=2.8,XI=1149,XS=82,XB_H=2552,XB_A=148,XP=449,SO=.3,SNO=5.4,SNH=7.9,SND=1.2,XND=5.3,SALK=4.9),
 dict(SI=30,SS=25,XI=900,XS=200,XB_H=1200,XB_A=60,XP=300,SO=.05,SNO=.4,SNH=20,SND=4,XND=10,SALK=6),
 dict(SI=30,SS=.9,XI=1149,XS=45,XB_H=2560,XB_A=150,XP=450,SO=2.4,SNO=10,SNH=1.7,SND=.7,XND=3,SALK=4.1),
 dict(SI=30,SS=.01,XI=100,XS=.05,XB_H=50,XB_A=2,XP=10,SO=.002,SNO=.003,SNH=.004,SND=.001,XND=.002,SALK=1.5)]
# ---- ASM2d
SP2={'SO2':'S_O2','SF':'S_F','SA':'S_A','SI':'S_I','SNH4':'S_NH4','SN2':'S_N2','SNO3':'S_NO3','SPO4':'S_PO4','SALK':'S_ALK','XI':'X_I','XS':'X_S','XH':'X_H','XPAO':'X_PAO','XPP':'X_PP','XPHA':'X_PHA','XAUT':'X_AUT','XMeOH':'X_MeOH','XMeP':'X_MeP'}
_b=dict(XI=1000.,XH=1500.,XAUT=100.,SI=30.,SN2=5.)
S2=[{**_b,**d} for d in (
 dict(SO2=.3,SF=6.,SA=3.,SNH4=.08,SNO3=.6,SPO4=.03,SALK=1.2,XS=120.,XPAO=900.,XPP=270.,XPHA=8.,XMeOH=20.,XMeP=30.),
 dict(SO2=.08,SF=15.,SA=8.,SNH4=.03,SNO3=.3,SPO4=.4,SALK=1.05,XS=300.,XPAO=1100.,XPP=15.,XPHA=20.,XMeOH=5.,XMeP=60.),
 dict(SO2=2.,SF=2.,SA=1.,SNH4=1.5,SNO3=9.,SPO4=5.,SALK=4.,XS=60.,XPAO=800.,XPP=200.,XPHA=40.,XMeOH=40.,XMeP=10.),
 dict(SO2=.7,SF=2.,SA=1.,SNH4=1.5,SNO3=1.2,SPO4=.01,SALK=1.5,XS=60.,XPAO=800.,XPP=300.,XPHA=4.,XMeOH=0.,XMeP=0.))]
P2={'fSI':('f_SI',0.),'YH':('Y_H',.625),'fXI':('f_XI_H',.1),'YPAO':('Y_PAO',.625),'YPO4':('Y_PO4',.4),'YPHA':('Y_PHA',.2),'YAUT':('Y_A',.24),
'Kh':('K_h',3.),'etaNO3_HYD':('eta_NO3',.6),'etafe':('eta_fe',.4),'KO2_HYD':('K_O2',.2),'KNO3_HYD':('K_NO3',.5),'KX':('K_X',.1),'muH':('mu_H',6.),'qfe':('q_fe',3.),'etaNO3_H':('eta_NO3_H',.8),'bH':('b_H',.4),'KO2_H':('K_O2_H',.2),'KF':('K_F',4.),'Kfe':('K_fe',4.),'KA_H':('K_A_H',4.),'KNO3_H':('K_NO3_H',.5),'KNH4_H':('K_NH4_H',.05),'KP_H':('K_P_H',.01),'KALK_H':('K_ALK_H',.1),
'qPHA':('q_PHA',3.),'qPP':('q_PP',1.5),'muPAO':('mu_PAO',1.),'etaNO3_PAO':('eta_NO3_PAO',.6),'bPAO':('b_PAO',.2),'bPP':('b_PP',.2),'bPHA':('b_PHA',.2),'KO2_PAO':('K_O2_PAO',.2),'KNO3_PAO':('K_NO3_PAO',.5),'KA_PAO':('K_A_PAO',4.),'KNH4_PAO':('K_NH4_PAO',.05),'KPS':('K_PS',.2),'KP_PAO':('K_P_PAO',.01),'KALK_PAO':('K_ALK_PAO',.1),'KPP':('K_PP',.01),'KMAX':('K_MAX',.34),'KiPP':('K_IPP',.02),'KPHA':('K_PHA',.01),
'muAUT':('mu_AUT',1.),'bAUT':('b_AUT',.15),'KO2_AUT':('K_O2_AUT',.5),'KNH4_AUT':('K_NH4_AUT',1.),'KALK_AUT':('K_ALK_AUT',.5),'KP_AUT':('K_P_AUT',.01),'kPRE':('k_PRE',1.),'kRED':('k_RED',.6),'KALK_PRE':('K_ALK_PRE',.5),
'iN_SF':('iN_SF',.03),'iN_XI':('iN_XI',.02),'iN_XS':('iN_XS',.04),'iN_BM':('iN_BM',.07),'iP_SF':('iP_SF',.01),'iP_XI':('iP_XI',.01),'iP_XS':('iP_XS',.01),'iP_BM':('iP_BM',.02),'iTSS_XI':('iTSS_XI',.75),'iTSS_XS':('iTSS_XS',.75),'iTSS_BM':('iTSS_BM',.9)}
ALK2={'KALK_H','KALK_PAO','KALK_AUT','KALK_PRE'}   # mol/m3; aquakin in kmol/m3
# ---- ADM1 (liquid kg/m3 as COD; S_IC kmolC, S_IN kmolN; gases kmol/m3)
LIQ='S_su S_aa S_fa S_va S_bu S_pro S_ac S_h2 S_ch4 S_IC S_IN S_I X_c X_ch X_pr X_li X_su X_aa X_fa X_c4 X_pro X_ac X_h2 X_I S_cat S_an'.split()
_v=lambda *a:dict(zip(LIQ+['G_h2','G_ch4','G_co2'],a))
S3=[_v(.0124,.0055,.1074,.0123,.014,.0176,.0893,2.5e-7,.0555,.0951,.0945,.1309,.1079,.0205,.0842,.0436,.3122,.9317,.3384,.3258,.1011,.6772,.2848,17.2162,0.,.0052,1.1e-6,.0254,.0138),
 _v(.5,.3,.4,.2,.1,.8,3.,5e-6,.02,.04,.06,.2,1.,.5,.6,.4,.5,.6,.3,.2,.1,.5,.2,10.,.02,.03,2e-5,.02,.02),
 _v(.05,.02,.2,.01,.03,.05,.3,3e-7,.05,.15,.16,.1,.3,.05,.1,.05,.4,1.,.3,.3,.1,.7,.3,15.,.04,.001,2e-6,.024,.015)]
def scaled(P,seed=1):
    r=random.Random(seed); return {k:(q,v*(r.uniform(.9,1.1))) for k,(q,v) in P.items()}
P2s=scaled(P2)
P1s=scaled(P1)
