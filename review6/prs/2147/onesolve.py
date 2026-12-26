"""Values scored together against each scored alone (value of value_and_grad, and design_criterion of fisher_information), in many settings."""
src=open('timing.py').read().split("m,r,C=oz()")[0].replace("case=sys.argv[1]","case='x'"); exec(src); m,r,C=oz(); E=aquakin.Experiment; worst={}
_d=ED._slsqp_design
def cap(p,x0,log,sign,layout,window,mi,tol):
    g=np.random.default_rng(0); n=len(x0); X=[x0,*ED._moved_samples(x0,layout,window)]
    y=np.array(x0); nc=len(layout.conc); y[n-nc:]=g.uniform(size=nc); X2=[y,*ED._moved_samples(y,layout,window)]
    for Z in (X,X2):
        Z=np.stack(Z); a=np.asarray(p.values(Z)); I=np.unique(np.r_[0,int(a.argmax()),int(a.argmin()),g.choice(len(Z),min(len(Z),14),replace=False)]); Z,a=Z[I],a[I]; b=np.array([float(p.value_and_grad(z)[0]) for z in Z]); f=np.isfinite(b); e=np.abs(a-b)/np.maximum(1e-300,np.abs(b)); e=np.where(np.isfinite(a)&f,e,0); i=int(e.argmax()); worst.setdefault(NM,[]).append((len(Z),float(e.max()),float(a[i]),float(b[i]),int((np.isfinite(a)!=f).sum()),int(a.argmax())==int(b.argmax()),int(np.where(np.isfinite(a),a,np.inf).argmin())==int(np.where(f,b,np.inf).argmin())))
    raise StopIteration
ED._slsqp_design=cap; DI._slsqp_design=cap
kw=dict(time_bounds=(0.,7200.),min_spacing=10.); ib={'initial_bounds':{'O3':(20.,150.)}}; fr=['k1','k2']; ob=dict(sigma=1.,observed_species=['O3']); T8=np.linspace(60,600,8); e=lambda s=1.,t=T8,**k:E(C*jnp.array([s,1.,1.]),t,**{**ob,**k})
g=np.random.default_rng(0); pd=np.asarray(m.default_parameters())*np.exp(.3*g.normal(size=(20,2)))
S={}
for c in ('D','A','E','modified_E'):
    S[c+' dose']=lambda c=c:aquakin.optimize_experiment(r,e(),fr,criterion=c,**kw,**ib)
    S[c+' free_ic']=lambda c=c:aquakin.optimize_experiment(r,e(),fr,criterion=c,free_ic=aquakin.FreeICConfig(['D']),**kw,**ib)
    S[c+' 3 exps']=lambda c=c:aquakin.optimize_experiment(r,[e(.6),e(1.,T8*1.1),e(2.,T8[:5])],fr,criterion=c,**kw,**ib)
    S[c+' base']=lambda c=c:aquakin.optimize_experiment(r,e(),fr,criterion=c,base=[e(1.,np.linspace(100,900,8)),e(2.)],**kw,**ib)
    S[c+' draws']=lambda c=c:aquakin.optimize_experiment(r,e(),fr,criterion=c,param_draws=pd,**kw,**ib)
S['D all together, subset']=lambda:aquakin.optimize_experiment(r,[e(.6),e(2.)],fr,subset=['k1'],free_ic=aquakin.FreeICConfig(['D']),base=[e()],param_draws=pd,**kw,initial_bounds={(0,'O3'):(20.,150.),(1,'D'):(5.,30.)})
S['D late starts']=lambda:aquakin.optimize_experiment(r,e(1.,7200-10*np.arange(7,-1,-1.)),fr,**kw,**ib)
for NM,f in S.items():
    try: f()
    except StopIteration: pass
    except Exception as x: print(NM,type(x).__name__,str(x)[:150]); continue
    print(f'{NM:24}',[(n,f'{q:.1e}',f'{a:.6g}',f'{b:.6g}','nonfinite mismatch',k,'same best',u,v) for n,q,a,b,k,u,v in worst[NM]],flush=True)
src2=open('disc.py').read().split("LOG={}")[1].split("DI._slsqp_design=wrap")[1].split("cases={")[0]; exec(src2)
for NM in ('buzzi_ferraris','hunter_reiner'):
    try: aquakin.optimize_discrimination(A,Bm,[E(jnp.array([20.,0.]),np.array([.5,1.,2.]),sigma=.3),E(jnp.array([40.,0.]),np.array([1.,3.]),sigma=.3)],criterion=NM,design=aquakin.DesignConfig(time_bounds=(0.,20.),min_spacing=.3,initial_bounds={'S':(2.,60.)}))
    except StopIteration: print(NM,worst[NM])
