"""A made at k0, taken up at V*A/(Ks+A) with tiny Ks. RIGHT: A=(k0-V)t (k0>V, Ks->0), P=Vt ; k0<V: P=k0 t, A=Ks k0/(V-k0)"""
from common import *
import pickle
m=load_model_from_file("kink.yaml"); c=m.default_conditions(); nm=list(m.parameters); print(nm)
res={}; rng=np.random.default_rng(1)
for rt,at in((1e-4,None),(1e-6,None),(1e-8,1e-12),(1e-10,1e-300),(1e-6,1e-300),(1e-12,1e-12)):
    R=BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IntegratorConfig(max_steps=8000)))
    g=np.random.default_rng(1)
    for i in range(80):
        k0,V=10**g.uniform(-3,6,2); Ks=10**g.uniform(-24,-6); A0=[0,1e-16,1e-10,1.,1e5][i%5]; T=10**g.uniform(-3,2)
        p=np.zeros(3); p[[n.endswith("k0") for n in nm]]=k0; p[[n.endswith("V") for n in nm]]=V; p[[n.endswith("Ks") for n in nm]]=Ks
        if A0+(k0-V)*T>1e-3*A0 and k0>V or A0+(k0-V)*T>1e-2*A0>0: A=A0+(k0-V)*T; P=V*T
        elif k0<V: A=Ks*k0/(V-k0); P=k0*T+A0-A
        else: A=P=np.nan
        STEPS.clear()
        try: y=np.asarray(R.solve(jnp.asarray([A0,0.,1.]),(0.,T),params=jnp.asarray(p)).C[-1]); jax.effects_barrier(); st=STEPS[0]; e=max(abs(y[0]-A),abs(y[1]-P))/max(abs(P),abs(A))/rt
        except Exception as ex: y=None; e=np.nan; st=type(ex).__name__
        res[(i,rt,at)]=(y,e,st)
    v=[res[(i,rt,at)] for i in range(80)]; print(rt,at,"fail",sum(x[0] is None for x in v),"err/rtol median",np.nanmedian([x[1] for x in v]),"max",np.nanmax([x[1] for x in v]),flush=True)
pickle.dump(res,open(f"kink_{'main' if '/main/' in aquakin.__file__ else 'pr'}.pkl","wb"))
