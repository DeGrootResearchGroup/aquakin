"""Derivatives of the tank's A(T) by the level, k, the period and the on-fraction. RIGHT: differences of the convolution."""
from c import *
m=tiny(); D=5.; T=20.05+0.3
P=tank(m); P.add_influent("feed",InfluentExpression(m,Q=500.,composition={"A":"K*step(on*P - mod(t - s, P))"},time_unit="d",constants={"K":100.,"on":.02,"P":1.,"s":.3}),to="a.in")
v=P.default_parameters(); nm=[n for n in P.parameter_names()]; print([n for n in nm])
kn=[n for n in nm if n.endswith("k")][0]; W=["feed.K",kn,"feed.on","feed.P","feed.s"]; ix=[P.parameter_index(n) for n in W]
def pulse(T,K,k,on,Pp,sh):
    lam=D+k; n=np.arange(-2,int(T/Pp)+2); a=np.clip(sh+n*Pp,0,T); b=np.clip(sh+(n+on)*Pp,0,T); return float(np.sum(D*K/lam*(np.exp(-lam*(T-b))-np.exp(-lam*(T-a)))))
def A(K=100.,k=.1,on=.02,P=1.,s=.3): return pulse(T,K,k,on,P,s)
R=[(A(K=101.)-A(K=99.))/2,(A(k=.101)-A(k=.099))/.002,(A(on=.0204)-A(on=.0196))/.0008,(A(P=1.0004)-A(P=.9996))/.0008,(A(s=.3004)-A(s=.2996))/.0008]
print("RIGHT",dict(zip(W,np.round(R,4))))
f=lambda q,**o:P.solve((0.,T),t_eval=jnp.array([0.,T]),y0=y0(P),params=q,**o).state[-1,0]
def show(l,fn):
    warnings.simplefilter("always")
    with warnings.catch_warnings(record=True) as w:
        try: r=fn(); print(TREE,f"{l:36s}",np.round(np.asarray(r),4),"warnings:",[str(x.message)[:200] for x in w if "aquakin" in str(x.filename) or "switch" in str(x.message)][:2],flush=True)
        except Exception as e: print(TREE,f"{l:36s}",type(e).__name__,str(e)[:420],flush=True)
for o in (3,5):
    show(f"grad stable o{o}",lambda:jax.grad(lambda q:f(q,integrator=IC(order=o)))(v)[jnp.array(ix)])
    show(f"grad through o{o}",lambda:jax.grad(lambda q:f(q,integrator=IC(order=o),diff=DifferentiationConfig(method="through_solve")))(v)[jnp.array(ix)])
    show(f"jvp through o{o}",lambda:[jax.jvp(lambda q:f(q,integrator=IC(order=o),diff=DifferentiationConfig(mode="forward",method="through_solve")),(v,),(jnp.zeros_like(v).at[i].set(1.),))[1] for i in ix])
for c in ("staggered","simultaneous"):
    show("solve_sensitivity "+c+" K,k",lambda:np.asarray(P.solve_sensitivity(v,W[:2],t_span=(0.,T),y0=y0(P),t_eval=jnp.array([0.,T]),settings=PlantSensitivitySettings(corrector=c))[2])[-1,0])
    show("solve_sensitivity "+c+" on",lambda:np.asarray(P.solve_sensitivity(v,["feed.on"],t_span=(0.,T),y0=y0(P),t_eval=jnp.array([0.,T]),settings=PlantSensitivitySettings(corrector=c))[2])[-1,0])
Ps=jnp.array([.7,1.,1.3]); show("vmap over P",lambda:jax.vmap(lambda p:f(v.at[ix[3]].set(p)))(Ps)); print("RIGHT vmap",[round(A(P=float(p)),4) for p in Ps])
P.register_stream("effluent","a.out") ; te=jnp.linspace(0,10.6,60)
tr=np.asarray(P.solve((0.,10.6),t_eval=te,y0=y0(P),params=v.at[ix[0]].set(130.).at[ix[1]].set(.4)).state)[:,:1]
def cal(fr,**k): 
    r=P.calibrate(jnp.asarray(obs),te,fr,observed_channels=["A"],y0=y0(P),t_span=(0.,10.6),**k); return [x for x in np.ravel([r.params[P.parameter_index(n)] if not isinstance(r.params,dict) else r.params[n] for n in fr])]
s1=np.array([pulse(float(t),130.,.4,.02,1.,.3) for t in te]); print("data solve vs convolution",float(np.abs(tr[:,0]-s1).max()))
obs=s1[:,None]; show("calibrate K,k (RIGHT 130 .4)",lambda:cal(["feed.K",kn])); show("calibrate feed.on",lambda:cal(["feed.on"])); show("calibrate feed.P",lambda:cal(["feed.P"]))
