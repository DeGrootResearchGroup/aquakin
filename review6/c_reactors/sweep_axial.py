"""Axial reactors: closed forms; scale and time invariance; inlet forms; sensitivities vs FD."""
from common import *
m=fx("simple_model"); cond=m.default_conditions()
# --- steady first order, Danckwerts closed-closed
def wd(Da,d):
    a=np.sqrt(1+4*Da*d); return 4*a*np.exp(.5/d)/((1+a)**2*np.exp(a/2/d)-(1-a)**2*np.exp(-a/2/d))
for d in (0.02,0.2,5.):
    out=[]
    for n in (25,50,100,200):
        r=DispersedFlowReactor(m,cond,AxialGeometry(10.,n),velocity=0.5,dispersion_number=d)
        out.append(float(r.steady_state({"A":1.0}).C[0,0])/wd(2.0,d)-1)
    print("steady d",d,out)
# --- scale invariance of the transient and steady
print("scale of the inlet, defaults (default_concentration A=1)")
te=jnp.linspace(1.,60.,30)
ref=None
for sc in (1.,1e-2,1e-4,1e-6,1e-8):
    r=DispersedFlowReactor(m,cond,AxialGeometry(10.,30),velocity=0.5,dispersion_number=0.05,inlet={"A":sc})
    s=r.solve(jnp.zeros(2),(0.,60.),te).C/sc; st=r.steady_state().C[0]/sc
    T=TanksInSeries(m,cond,5,20.,inlet={"A":sc}).solve(jnp.zeros(2),(0.,60.),te).C/sc
    if ref is None:
        rt=SolverSettings(rtol=1e-10)
        ref=DispersedFlowReactor(m,cond,AxialGeometry(10.,30),velocity=0.5,dispersion_number=0.05,inlet={"A":1.},settings=rt).solve(jnp.zeros(2),(0.,60.),te).C
        refT=TanksInSeries(m,cond,5,20.,inlet={"A":1.},settings=rt).solve(jnp.zeros(2),(0.,60.),te).C
        ss=st
    print(sc,"disp max err/inlet",float(jnp.abs(s-ref).max()),"tanks",float(jnp.abs(T-refT).max()),"steady vs sc=1",float(jnp.abs(st-ss).max()))
