"""Flowsheet and reactor profiles with two free rates, table and sigma in kg/m3 against the same in g/m3, and SciPy."""
import sys; sys.argv=['x']; exec(open('fs.py').read().split("if __name__")[0])
from scipy.optimize import minimize_scalar
import json,subprocess,os
(R/'models/m.yaml').write_text((R/'models/m.yaml').read_text().replace("reactions: [","reactions: [{name: q, rate: \"kb*[B]\", stoichiometry: {B: -1}},").replace("parameters: {","parameters: {kb: {value: 0.5, units: 1/d, transform: positive_log, bounds: [0.001, 50.0]}, "))
s=yaml.safe_load((R/'flowsheet.yaml').read_text()); s['models']['m'].pop('sha256',None); (R/'flowsheet.yaml').write_text(yaml.safe_dump(s,sort_keys=False))
from scipy.linalg import expm
def sim(k,kb,cstr=True): 
    D=1. if cstr else 0.; M=np.array([[-D-k,0,200*D],[.6*k,-D-kb,0],[0,0,0]]); return np.array([(expm(M*x)@[0 if cstr else 200.,0,1.])[:2] for x in t])
ks=np.linspace(1.4,2.8,15)
for cstr in (True,False):
    Z=sim(2.,.7,cstr)+np.random.default_rng(5).normal(0,[3.,6.],(6,2)); L=lambda k,kb:.5*np.sum(((sim(k,kb,cstr)-Z)/[3.,6.])**2); P=lambda k:minimize_scalar(lambda x:L(k,np.exp(x)),bounds=(-5,3),method='bounded',options=dict(xatol=1e-9)).fun
    b=minimize_scalar(P,bounds=(1.,4.),method='bounded',options=dict(xatol=1e-8)); 
    for delta,lev in ((1.92,.95),(1.353,.90)):
        ci=[brentq(lambda k:P(k)-b.fun-delta,.7,b.x),brentq(lambda k:P(k)-b.fun-delta,b.x,5.)]
        for F,u in ((1,''),(1e-3,' [kg/m3]')):
            d=R/f'studies/p{cstr}{delta}{F}'; d.mkdir(parents=True); c='tank.' if cstr else ''
            (d/'d.csv').write_text(f't,{c}A{u},{c}B\n'+'\n'.join(f'{a!r},{x*F!r},{y!r}' for a,x,y in zip(t.tolist(),Z[:,0].tolist(),Z[:,1].tolist()))+'\n')
            q=dict(kind='profile',profile='m.k' if cstr else 'k',free=['m.k','m.kb'] if cstr else ['k','kb'],grid=ks.tolist(),sigma=[3.*F,6.],use_priors=False)
            q|=dict(observables=[{'stream':'tank','channels':['A','B']}],data='d.csv') if cstr else dict(reactor={'model':'../../models/m.yaml'},experiments=[{'data':'d.csv','initial':{'A':200.}}],observed=['A','B'])
            if delta!=1.92: q['delta']=delta
            (d/'study.yaml').write_text(yaml.safe_dump({'study':q}))
            try: run_study(d); r=yaml.safe_load((d/'results/profile.yaml').read_text()); print('tank' if cstr else 'batch',u or '(none)','GOT ci',np.round(r['ci'],4),'level',r.get('level'),'RIGHT',np.round(ci,4),lev)
            except Exception as e: print('ERR',str(e)[:300])
# worker
W=str(R); (R/'d.csv').write_text('t,tank.A [kg/m3]\n'+'\n'.join(f'{a},{x}' for a,x in zip(t,Z[:,0]/1e3))+'\n'); st=dict(kind='calibrate',observables=[{'stream':'tank','channels':['A']}],free=['m.k'],data='../../d.csv',sigma=.003)
os.chdir(R); rq=[('create_study',{'project':W,'name':'nw','study':st}),('freeze_study',{'path':'studies/nw'}),('read_study',{'path':'studies/nw'}),('copy_study',{'path':'studies/nw','name':'nw2'}),('rename_study',{'path':'studies/nw2','name':'nw3'}),('unfreeze_study',{'path':'studies/nw3'}),('update_study',{'path':'studies/nw3','study':{**st,'integrator':{'dtmax':.1}}}),('list_studies',{'project':'.'}),('check_model',{'path':'models/m.yaml'})]
p=subprocess.run([sys.executable,'-m','aquakin','serve'],input='\n'.join(json.dumps({'id':i,'command':c,**k}) for i,(c,k) in enumerate(rq))+'\n',capture_output=True,text=True)
for l in p.stdout.splitlines(): r=json.loads(l); print('worker',rq[r['id']][0],(json.dumps(r.get('result'))[:170] if r['ok'] else 'ERR '+r['error'][:260]))
p=subprocess.run([sys.executable,'-m','aquakin','study','run','--json','studies/nw'],capture_output=True,text=True); print('run of a frozen study by CLI:',p.stdout.strip().splitlines()[-1][:200])
