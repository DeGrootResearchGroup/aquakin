"""Every kind of plant study on 4 small plants, with an override, against the direct Python calls.
RIGHT: the direct call with the same settings (fitted value also checked against the truth in the data)."""
import sys,shutil,yaml,time,warnings
from gp import *
from aquakin.study import run_study,study_results,read_results,study_charts,read_table
from aquakin.study.charts import chart_specs
from aquakin.plant import calibrate_plant
which=sys.argv[1]; b=ALL[which]
D=pathlib.Path(__file__).parent/'proj'/which; shutil.rmtree(D,ignore_errors=True); D.mkdir(parents=True)
p=b(); p.to_spec(str(D/'flowsheet.yaml'))
extra=dict(tanks='sp.rec',store='st.output_flow',sbr='sbr.decant_flow',ctl='pi.setpoint')[which]
xv=dict(tanks=250.,store=80.,sbr=450.,ctl=14.)[which]
K='decay2.r1.k'
OV={K:3.0,extra:xv}
def st(n,**kw):
    d=D/'studies'/n; d.mkdir(parents=True); (d/'study.yaml').write_text(yaml.safe_dump({'study':kw},sort_keys=False)); return d
def run(n,**kw):
    d=st(n,**kw); t=time.time()
    try: s=run_study(d); r=study_results(d); print('==',n,s.state,'warn',getattr(s,'warnings',None),round(time.time()-t,1)); return d,r
    except Exception as e: print('==',n,'EXC',type(e).__name__,str(e)[:600]); return d,None
q=p.parameter_values(OV)
tt=np.linspace(0,2,41)
sol=p.solve((0.,2.),jnp.asarray(tt),params=q); e=p.stream(sol,'effluent')
A=np.asarray(e.C)[:,0]; Q=np.asarray(e.Q)
def cmp(n,g,r,tol=1e-6):
    g=np.asarray(g,float); r=np.asarray(r,float); d=np.max(np.abs(g-r))/max(np.max(np.abs(r)),1e-12); print('   ',n,'OK' if d<tol else '***DIFF',f'{d:.2e}', '' if d<tol else (g.ravel()[:6],r.ravel()[:6]))
LIM=[dict(stream='effluent',channel='A',max=15.,basis='mean',period=.5),dict(stream='effluent',channel='A',max=15.,basis='max'),dict(stream='effluent',channel='A',max=12.,basis='time_above',allowed=.1),dict(stream='effluent',channel='A',max=1500.,basis='load')]
T=dict(t_span=[0,2],t_eval=dict(start=0,stop=2,num=41))
d,r=run('sim',kind='simulate',parameters=OV,time=T,streams=['effluent'],observables=[dict(stream='effluent',channels=['COD','AB = 2*[A] + [B]'])])
if r:
    rr=read_results(d,'streams'); cmp('sim A',rr['columns']['effluent.A'],A); cmp('sim Q',rr['columns']['effluent.Q'],Q)
    for c,s in chart_specs(d,'effluent',['A','Q','COD','AB']):
        cmp('chart '+c+' '+s.title,s.series[0].y,{'A':A,'Q':Q,'COD':A+np.asarray(e.C)[:,1],'AB':2*A+np.asarray(e.C)[:,1]}[c]); 
d,r=run('ev',kind='evaluate',simulation='sim',window=[.5,2.],channels=['COD','A'],limits=LIM)
def L(): return [Limit(**{k:v for k,v in l.items()}) for l in LIM]
ev=p.evaluate(sol,settings=EvaluationSettings(window=(.5,2.),channels=('COD','A'),limits=tuple(L())))
if r:
    print('   study',r['evaluation']['effluent'],r['table']['value'],r['table']['passed'])
    print('   direct',ev.effluent,[ (x.value,x.passed) for x in ev.compliance])
    ww=(tt>=.5-1e-9); tw=tt[ww]; I=lambda y: np.trapezoid(y[ww],tw)
    print('   hand mean A',(I(Q*A)/I(Q)) if I(Q) else None,'load',I(Q*A)/1.5)
    for c,s in chart_specs(d): print('   chart',c,s.title,'|',s.description,[ (x.label,len(x.y)) for x in s.series],s.spans)
d,r=run('scen',kind='scenarios',parameters={K:3.0},scenarios={'base':{},'x':{extra:xv}},time=T,streams=['effluent'],limits=LIM[:2])
if r:
    tb=read_table(d/'results'/'comparison.csv'); print('  ',{k:v for k,v in tb.items() if k in('scenario',extra,'limit_1','limit_2','effluent.COD','effluent.COD.load')})
    e0=p.evaluate(sol,settings=EvaluationSettings(limits=tuple(L()[:2]))); print('   direct x',[x.value for x in e0.compliance],e0.effluent)
    s=dict(chart_specs(d,'effluent',['A']))['A']; cmp('scen chart x',[x for x in s.series if x.label=='x'][0].y,A)
d,r=run('sweep',kind='scenarios',sweep={K:[3.0,1.0],extra:[xv,xv*1.1]},time=T,streams=['effluent'],limits=LIM[:1])
if r:
    for c,s in chart_specs(d)[-1:]: print('  ',c,s.title,[(x.label,x.x,x.y) for x in s.series])
# fits
truth=3.0; rng=np.random.default_rng(0); ti=tt[4::4]; Ai=A[4::4]+.3*rng.standard_normal(len(ti)); Bi=np.asarray(e.C)[4::4,1]+.5*rng.standard_normal(len(ti))
data='t,effluent.A,effluent.B\n'+''.join(f'{a!r},{b_!r},{c!r}\n' for a,b_,c in zip(map(float,ti),map(float,Ai),map(float,Bi)))
OBS=[dict(stream='effluent',channels=['A','B'])]; X={extra:xv}; qx=p.parameter_values(X)
def withdata(n,**kw):
    d=D/'studies'/n; d.mkdir(parents=True); (d/'data.csv').write_text(data); (d/'study.yaml').write_text(yaml.safe_dump({'study':kw},sort_keys=False)); t=time.time()
    try: s=run_study(d); print('==',n,s.state,round(time.time()-t,1)); return d,study_results(d)
    except Exception as ex: print('==',n,'EXC',type(ex).__name__,str(ex)[:600]); return d,None
com=dict(free=[K],observables=OBS,data='data.csv',sigma=[.3,.5],parameters=X)
kw=dict(observables=[('effluent',['A','B'])],params=qx,loss='nll',sigma=jnp.array([.3,.5]))
obs=np.stack([Ai,Bi],1)
d,r=withdata('cal',kind='calibrate',laplace=True,**com)
if r:
    c=p.calibrate(obs,ti,[K],laplace=True,**kw); s=r['summary'] if 'summary' in r else r; print('  ',str(s)[:500]); print('   direct',c.params_named,c.std if hasattr(c,'std') else '')
    # hand: Gauss-Newton std by finite differences
    def pr(k): 
        ss=p.stream(p.solve((0.,2.),jnp.asarray(ti),params=p.parameter_values({**X,K:k}),rtol=1e-9),'effluent'); return np.asarray(ss.C)[:,:2]
    k=c.params_named[K]; J=(pr(k*1.001)-pr(k*.999))/(.002*k); F=(J**2/np.array([.3,.5])**2).sum(); print('   hand GN std',F**-.5,'chi2 min check', [((obs-pr(kk))**2/np.array([.3,.5])**2).sum() for kk in (k*.99,k,k*1.01)])
    for cc,sp in chart_specs(d)[:1]: print('  ',cc,sp.title,[(x.label,np.asarray(x.y)[:3]) for x in sp.series],Ai[:3])
com2=dict(com); com2['free']=[K,extra]
d,r=withdata('prof',kind='profile',profile=K,grid=dict(start=2.7,stop=3.3,num=7),**com2)
if r:
    from scipy.optimize import minimize_scalar
    def pr2(k,x):
        ss=p.stream(p.solve((0.,2.),jnp.asarray(ti),params=p.parameter_values({extra:float(x),K:float(k)}),rtol=1e-8),'effluent'); return np.asarray(ss.C)[:,:2]
    g=np.linspace(2.7,3.3,7); ch=np.array([minimize_scalar(lambda x: .5*((obs-pr2(kk,x))**2/np.array([.3,.5])**2).sum(),bounds=(.3*xv,2.5*xv),method='bounded',options=dict(xatol=1e-4*xv)).fun for kk in g]); tb=r['table']; print('   study',tb['delta_loss'],'\n   hand ',ch-ch.min(),r['summary'])
d,r=run('fish',kind='fisher',free=[K],observables=OBS,parameters=OV,sigma=[.3,.5],t_obs=[float(x) for x in ti])
if r: print('  ',str(r.get('summary',r))[:400]); J=(pr(3*1.001)-pr(3*.999))/.006; print('   hand std',((J**2/np.array([.3,.5])**2).sum())**-.5)
d,r=run('rank',kind='rank',free=[K],parameters=OV,t_obs=[float(x) for x in ti],candidates=[dict(name='a',observables=[dict(stream='effluent',channels=['A'])],sigma=.3),dict(name='b',observables=[dict(stream='effluent',channels=['B'])],sigma=.5)])
if r:
    v=(J**2/np.array([.3,.5])**2).sum(0); print('  ',r.get('table'),'hand log det (theta/log theta)',np.log(v),np.log(v*9))
d,r=run('post',kind='posterior',fit='cal',n_chains=2,n_draws=400,n_warmup=100)
if r:
    g=np.linspace(k-6*F**-.5,k+6*F**-.5,41); ll=np.array([-.5*((obs-pr(kk))**2/np.array([.3,.5])**2).sum() for kk in g])-np.log(g); w=np.exp(ll-ll.max()); w/=w.sum(); mu=(w*g).sum(); print('  ',str(r.get('summary',r))[:900],'\n   quadrature mean',mu,'std',((w*(g-mu)**2).sum())**.5)
