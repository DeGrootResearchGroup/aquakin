exec(open("2103/n/h.py").read())
F=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.,XND=10.,SALK=7.)
def plant(seed=None,d=D):
    p=Plant("two",time_unit="d"); p.add_unit(MixerUnit("mix",model=A,input_port_names=["feed","reject","ras"])); p.add_unit(CSTRUnit("tank",A,300.,["in"],conditions={"T":288.15})); p.add_unit(RatioSplitter("split",A,{"ras":.5,"on":.5})); p.add_unit(IdealThickener("thickener",A,target_tss_percent=3.)); p.add_unit(ADM1DigesterUnit("digester",d,volume=200.))
    p.add_influent("feed",A.influent(F,Q=1000.,T=288.15),to="mix.feed"); p.connect("mix","tank"); p.connect("tank","split"); p.connect("split.on","thickener"); p.connect("split.ras","mix.ras"); p.connect("thickener.underflow","digester",translator=ASM1toADM1(A,d))
    if seed is not None: seed=Stream(Q=jnp.asarray(5.),C=jnp.asarray(seed[1]),model=seed[0],scalars={"T":jnp.asarray(288.15)})
    p.connect("digester","mix.reject",translator=ADM1toASM1(d,A),initial_value=seed); return p
sol=lambda p,**k:np.asarray(p.solve((0,1.),t_eval=jnp.array([1.]),rtol=1e-8,**k).state[-1])
_tr=tr
def tr(n,f): _tr(n,f); jax.clear_caches()
import gc
b=sol(plant()); st=lambda p:np.asarray(p.run_to_steady_state().state); bs=None
def cmp(x,r): return f"max rel diff {np.max(np.abs(x-r)/(np.abs(r)+1e-3)):.1e}"
import jax
for n,s in (("source default",(D,D.default_concentrations())),("destination default",(A,A.default_concentrations())),("destination 5x",(A,5*A.default_concentrations())),("a renamed ASM1 copy",(cp("asm1","mine"),A.default_concentrations())),("third model asm3",(lambda m:(m,m.default_concentrations()))(aquakin.load_model("asm3")))):
    tr("dynamic "+n,lambda:cmp(sol(plant(s)),b)); n.startswith("dest") and tr("compiled "+n,lambda:cmp(sol(plant(s).compile()),b))
tr("wrong length, dest",lambda:cmp(sol(plant((A,jnp.ones(5)))),b)); tr("wrong length, source",lambda:cmp(sol(plant((D,jnp.ones(5)))),b))
tr("wrong length, 13 values said to be ADM1",lambda:cmp(sol(plant((D,jnp.ones(13)))),b))
def ss():
    r=plant().steady_state().state
    return [cmp(np.asarray(plant(s).steady_state().state),np.asarray(r)) for s in ((D,D.default_concentrations()),(A,A.default_concentrations()))]
tr("steady state, seed in source / destination",ss)
def gr():
    p=plant((A,A.default_concentrations())); q=plant(); p.check();q.check(); P=p.default_parameters(); i=p.parameter_index("asm1.i_XB"); o=[]
    for pl in (p,q):
        f=lambda v: jnp.sum(pl.solve((0,1.),t_eval=jnp.array([1.]),params=P.at[i].set(v),rtol=1e-9).C_named("digester","S_IN")); h=1e-4; o.append((float(jax.grad(f)(.086)),float((f(.086+h)-f(.086-h))/2/h)))
    return o
tr("grad dS_IN/di_XB AD,FD seeded / unseeded",gr)
