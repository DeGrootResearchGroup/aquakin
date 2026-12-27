"""How often does a cycle end in a StepCollapseError? Clean-water starts (atol from a zero state) and ordinary ones; round periods and phases."""
from c import *
from collections import Counter
m=tiny(); P=tank(m); P.add_influent("feed",InfluentExpression(m,Q=500.,composition={"A":"100*step(on*P - mod(t - s, P))"},time_unit="d",constants={"on":.25,"P":1.,"s":0.}),to="a.in")
v=P.default_parameters(); ix=[P.parameter_index("feed."+n) for n in("on","P","s")]
for start in (0.,20.):
    for lab,o in (("order 3",{}),("order 5",dict(integrator=IC(order=5))),("forward_fast",dict(forward_fast=True))):
        c=Counter(); ex=[]
        for p in (.1,.2,.3,.6,.7,1.,1.1,3.3,1/24,7.):
            for on in (.02,.25):
                for sh in (0.,.3):
                    q=v.at[jnp.array(ix)].set(jnp.array([on,p,sh])); T=20*p+.013
                    try: r=float(P.solve((0.,T),t_eval=jnp.array([0.,T]),y0=y0(P).at[0].set(start),params=q,**o).state[-1,0]); w=conv("100*step(on*P-mod(t-s,P))".replace("t-s","t-sh"),0,T,5.1,5.,n=400000,on=on,P=p,sh=sh)+start*np.exp(-5.1*T); z="right" if abs(r-w)<5e-3*w+1e-4 else "wrong"
                    except Exception as e: z=type(e).__name__
                    c[z]+=1; 
                    if z not in("right",): ex.append((round(p,4),on,sh,z[:6]))
        print(TREE,"tank start",start,lab,dict(c),ex[:9],flush=True)
gm=AxialGeometry(length=100.,n_cells=20); co=SpatialConditions.uniform(1,T=293.15); R=DispersedFlowReactor(m,co,gm,2000.,dispersion=5000.)
for C0 in (0.,20.):
    for ex in ("100*step(0.02-mod(t,1))","100*step(0.02-mod(t-0.3,1))","100*step(0.1-mod(t,0.7))","20+10*step(0.25-mod(t,0.5))","100*step(t-0.3)","100*(step(t-1.3)-step(t-1.32))"):
        t=time.time(); STEPS.clear()
        try: s=R.solve(jnp.full(2,C0),(0.,5.03),jnp.array([0.,5.03]),inlet={"A":ex}); jax.effects_barrier(); print(TREE,"dispersed C0",C0,ex,"outlet",float(np.asarray(s.C)[-1,0]),STEPS,f"{time.time()-t:.0f}s",flush=True)
        except Exception as e: print(TREE,"dispersed C0",C0,ex,type(e).__name__,str(e)[60:190],f"{time.time()-t:.0f}s",flush=True)
