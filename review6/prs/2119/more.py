"""Posterior and profile of a unit-stated study; steady with two observables; dtmax simulate; constants replaced; BOM influent; windows."""
import sys; sys.argv=['x']; exec(open('fs.py').read().split("if __name__")[0])
from aquakin.study import study_results,read_results
import subprocess,json
def run(name,s,files={}):
    d=R/'studies'/name; d.mkdir(parents=True,exist_ok=True); [ (d/k).write_bytes(v) for k,v in files.items()]; (d/'study.yaml').write_text(yaml.safe_dump({'study':s},allow_unicode=True))
    try: run_study(d); return d
    except Exception as e: print(name,'ERR',type(e).__name__,str(e)[:300]); return None
txt=lambda F:('t,tank.A'+(' [kg/m3]' if F!=1 else '')+'\n'+'\n'.join(f'{a},{b*F!r}' for a,b in zip(t.tolist(),Y[:,0].tolist()))+'\n').encode()
# profile, right by root finding on the misfit
o=lambda k:.5*np.sum((f(k)[:,0]-Y[:,0])**2)/9; ks=np.linspace(1.7,2.6,19); k0=right(['A'],[3.])[0]; ci=[brentq(lambda k:o(k)-o(k0)-1.92,1.2,k0),brentq(lambda k:o(k)-o(k0)-1.92,k0,3.5)]
for F,sg in ((1,3.),(1e-3,.003)):
    d=run(f'pr{F}',dict(kind='profile',observables=[{'stream':'tank','channels':['A']}],free=['m.k','feed.Q'] if 0 else ['m.k'],profile='m.k',grid=ks.tolist(),data='d.csv',sigma=sg,use_priors=False),{'d.csv':txt(F)})
    if d: print('profile factor',F,yaml.safe_load((d/'results/profile.yaml').read_text()),'RIGHT',ci)
c={}
for F,sg in ((1,3.),(1e-3,.003)):
    run(f'c{1 if F==1 else 2}',dict(kind='calibrate',observables=[{'stream':'tank','channels':['A']}],free=['m.k'],data='d.csv',sigma=sg,use_priors=False,laplace=True),{'d.csv':txt(F)}); d=run(f'po{1 if F==1 else 2}',dict(kind='posterior',fit=f'c{1 if F==1 else 2}',n_chains=2,n_draws=300,n_warmup=200))
    if d: x=np.genfromtxt(d/'results/draws.csv',delimiter=',',names=True); v=x[x.dtype.names[-1]]; print('posterior factor',F,v.mean(),v.std(),'fit RIGHT',right(['A'],[3.]))
d=run('st2',dict(kind='simulate',streams=['tank'],observables=[{'stream':'tank','channels':['A']},{'stream':'tank','channels':['COD','tot = [A] + [B]']}])); print('steady two observables',d and (d/'results/measured.yaml').read_text().replace('\n',' '),'RIGHT A',200/2.5,'COD',200/2.5+.6*120)
a=run('sm',dict(kind='simulate',streams=['tank'],time={'t_span':[0,3],'t_eval':t.tolist()})); b=run('smd',dict(kind='simulate',streams=['tank'],time={'t_span':[0,3],'t_eval':t.tolist()},integrator={'dtmax':.001,'max_steps':200000}))
for q in (a,b):
    if q: x=np.genfromtxt(q/'results/streams.csv',delimiter=',',names=True); print('simulate max|A-exact|',abs(x['tankA']-f(1.5)[:,0]).max())
# influent table with BOM, decimal comma, degC header
tab='t;Q;A;B;T\n0;100;200;0;288,15\n3;100;200;0;288,15\n'
for enc in ('utf-8','utf-8-sig','cp1252'):
    for tb in (tab,tab.replace(';','|').replace(',','.').replace('|',',')):
        d=run('inf',dict(kind='simulate',streams=['tank'],influents={'feed':'f.csv'},time={'t_span':[0,3],'t_eval':t.tolist()}),{'f.csv':tb.encode(enc)})
        if d: x=np.genfromtxt(d/'results/streams.csv',delimiter=',',names=True); print('influent',enc,tb[1],'max|A-exact|',abs(x['tankA']-f(1.5)[:,0]).max()); shutil.rmtree(d)
        else: shutil.rmtree(R/'studies/inf',ignore_errors=True)
