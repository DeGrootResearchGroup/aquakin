import aquakin,os,shutil,numpy as np,warnings,yaml
from aquakin.study import *
P='pe'; n=0
def go(label,s,run=True,read=None):
    global n;n+=1; nm=f's{n}'; shutil.rmtree(f'{P}/studies/{nm}',ignore_errors=True)
    try:
        create_study(P,nm,s)
        if run: run_study(f'{P}/studies/{nm}')
        r='OK '+(str(read(f'{P}/studies/{nm}'))[:400] if read else '')
    except Exception as e: r=type(e).__name__+': '+str(e)[:420]
    print(f'[{label}] ({nm})',r,flush=True); return nm
T={'t_span':[0,1],'t_eval':{'start':0,'stop':1,'num':25}}
O=[{'stream':'effluent','channels':['SNH','TSS']}]
go('steady+integrator',{'kind':'simulate','streams':['effluent'],'integrator':{'rtol':1e-7}})
a=go('time none states',{'kind':'simulate','time':T,'states':'none','boundaries':False,'observables':O})
E=lambda sim,**k:{'kind':'evaluate','simulation':sim,**k}
L=lambda s,**k:[{'stream':s,'channel':'TSS','max':30.,**k}]
go('limit unsaved',E(a,limits=L('ras')))
b=go('add stream',{'kind':'simulate','time':T,'states':'none','boundaries':False,'streams':['ras','effluent']}); rd=lambda p:(open(p+'/results/compliance.csv').read().split('\n')[1],study_results(p)['evaluation']['notes'])
go('advised1',E(b,limits=L('ras')),read=rd)
c=go('states all',{'kind':'simulate','time':T,'streams':[]}); go('advised2',E(c,limits=L('ras')),read=rd)
for s in (a,c):
    try: print('mass_balance',s,{k:v.get('relative_imbalance') if isinstance(v,dict) else v for k,v in study_mass_balance(f'{P}/studies/{s}')['components'].items()} )
    except Exception as e: print('mass_balance',s,type(e).__name__,str(e)[:300])
    for t in('stream:ras','stream:effluent'):
        try: print('  read',t,read_results(f'{P}/studies/{s}',t,columns='*.SNH',stats=True)['stats'])
        except Exception as e: print('  read',t,type(e).__name__,str(e)[:300])
go('window on steady',E('sim',window=[1,2])); go('percentile steady',E('sim',limits=L('effluent',basis='percentile',q=95)))
go('flowsheet key unknown',{'kind':'simulate','streams':['effluent'],'sigma':1.})
go('sigma none',{'kind':'calibrate','free':['asm1.muA'],'observables':O,'data':'x.csv'},run=False)
go('sigma+estimate',{'kind':'calibrate','free':['asm1.muA'],'observables':O,'data':'x.csv','sigma':1.,'estimate_sigma':True},run=False)
go('sigma len',{'kind':'fisher','free':['asm1.muA'],'observables':O,'t_obs':[1,2],'sigma':[1,2,3]},run=False)
go('scenario name',{'kind':'scenarios','scenarios':{'low/air':{'aer.kla':80}}}); go('channel typo',{'kind':'simulate','observables':[{'stream':'effluent','channels':['NH4']}]}); go('param typo',{'kind':'simulate','streams':['effluent'],'parameters':{'asm1.mua':.5}}); go('param T C',{'kind':'simulate','streams':['effluent'],'parameters':{'aer.T':15}})
go('BOD observable',{'kind':'simulate','observables':[{'stream':'effluent','channels':['BOD']}]}); go('eval BOD+Q',E('sim',channels=['BOD','Q','BOD5 = 0.65*[SS] + 0.65*[XS]']),read=lambda p:study_results(p)['evaluation']['effluent'])
go('order 4',{'kind':'simulate','streams':['effluent'],'time':T,'integrator':{'order':4}})
print(estimate_results(f'{P}/studies/{c}'))
# relative sigma, sigma_floor vs python
f=go('fisher rel',{'kind':'fisher','free':['asm1.muA'],'observables':[{'stream':'effluent','channels':['SNH']}],'t_obs':[.5,1.],'sigma':.1,'relative_sigma':True,'sigma_floor':.5},read=lambda p:study_results(p)['summary'])
f=go('fisher abs .5',{'kind':'fisher','free':['asm1.muA'],'observables':[{'stream':'effluent','channels':['SNH']}],'t_obs':[.5,1.],'sigma':.5},read=lambda p:study_results(p)['summary'])
f=go('fisher hours',{'kind':'fisher','free':['asm1.muA'],'observables':[{'stream':'effluent','channels':['SNH']}],'t_obs':[12.,24.],'time_unit':'h','sigma':.5},read=lambda p:study_results(p)['summary'])
