import sys; sys.argv=['x',sys.argv[1]]; exec(open('run.py').read().split("ks=[]")[0])
def end(o3,br,pH,sc,CT,t,sink=0.,pk=8.8,ov={}):
    p=m.parameter_values({'pKa_HOBr':pk,**ov}); s=solve(start(O3=o3,Br=br,C_T=CT),pH,sc,np.array([0.,t/2,t]),p,sink); return float(np.asarray(s.C).reshape(3,-1)[-1,ix['BrO3-']])*127.9e6
for lbl,a in {'example pH7.5 1e-4 O3 1e-5 Br 5e4 600s':(1e-4,1e-5,7.5,5e4,0.,600.),'same scav 1e4':(1e-4,1e-5,7.5,1e4,0.,600.),'same scav 1e6':(1e-4,1e-5,7.5,1e6,0.,600.),'50ug/L Br, 2 mg/L O3, pH8 5e4, 20 min':(4.17e-5,6.3e-7,8.,5e4,0.,1200.),'50ug/L Br pH7':(4.17e-5,6.3e-7,7.,5e4,0.,1200.)}.items():
    print(tag,lbl,*['%.3f'%end(*a,sink=k) for k in ((0.,2e3,1e4) if has else (0.,))],flush=True)
x,y=np.array(v.FIGURE_10_SQUARES).T
KN={'a':'OH_Br_oxidation.k_OH_Br'}
if tag in('a','c01'):
    ov={'O3_decay_OH.k_dec':75.,'OH_HOBr_to_bromate.k_OH_HOBr':4e9,'OH_HOBr_to_bromate.k_OH_OBr':9e9}
    ov.update({KN['a']:1.1e10} if tag=='a' else {'OH_Br_O3.k5':1.1e10,'OH_Br_NOM.k5':1.1e10})
    b=m.parameter_values; object.__setattr__(m,'parameter_values',lambda d:b({**d,**ov}))
    r=exposure_run(2.,1.,x,v.SQUARES_SCAVENGING,0.)[0]/y; print(tag,'all OH constants at top, carbonate a sink: %.2f-%.2f med %.2f'%(r.min(),r.max(),np.median(r)))
