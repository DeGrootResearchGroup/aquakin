"""(a) the cells where the branch collapses, one by one. (b) the docs' contactor basin and others with a pulse train, and what helps."""
from c import *
m=tiny(); P=tank(m); P.add_influent("feed",InfluentExpression(m,Q=500.,composition={"A":"100*step(on*P - mod(t - s, P))"},time_unit="d",constants={"on":.25,"P":1.,"s":0.}),to="a.in")
v=P.default_parameters(); ix=[P.parameter_index("feed."+n) for n in("on","P","s")]
for lab,o in (("order 3",{}),("ff",dict(forward_fast=True))):
    for p in (3.3,5.,7.,14.,30.):
        for on in (.02,.25):
            for sh in (0.,.3):
                q=v.at[jnp.array(ix)].set(jnp.array([on,p,sh])); T=20*p+.013
                try: r=float(P.solve((0.,T),t_eval=jnp.array([0.,T]),y0=y0(P),params=q,**o).state[-1,0]); w=conv("100*step(on*P-mod(t-sh,P))",0,T,5.1,5.,n=2000000,on=on,P=p,sh=sh); z=f"{r:.4g}/{w:.4g}"
                except Exception as e: z=type(e).__name__
                print(TREE,lab,"P",p,"on",on,"shift",sh,z,flush=True)
gm=AxialGeometry(length=100.,n_cells=20); co=SpatialConditions.uniform(1,T=293.15); IC=IntegratorConfig
def d(lab,ex,T,C0=0.,v=2000.,D=5000.,n=20,**k):
    R=DispersedFlowReactor(m,co,AxialGeometry(length=100.,n_cells=n),v,dispersion=D,settings=SolverSettings(**k))
    try: s=R.solve(jnp.full(2,C0),(0.,T),jnp.linspace(0,T,2001),inlet={"A":ex}); y=np.asarray(s.C)[:,0]; print(TREE,"dispersed",lab,ex,"mean outlet",round(float(y.mean()),4),flush=True)
    except Exception as e: print(TREE,"dispersed",lab,ex,type(e).__name__,str(e)[60:150],flush=True)
X="100*step(0.02-mod(t,1))"
d("default",X,4.); d("order 5",X,4.,integrator=IC(order=5)); d("rtol 1e-4",X,4.,rtol=1e-4); d("atol 1e-6",X,4.,atol=1e-6); d("persistent",X,4.,integrator=IC(persistent_newton=True)); d("slow basin v=100 D=500",X,4.,v=100.,D=500.); d("v=20 D=100",X,40.,v=20.,D=100.); d("n=5",X,4.,n=5)
