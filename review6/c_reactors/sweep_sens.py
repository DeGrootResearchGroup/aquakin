"""solve_sensitivity, jacrev, jacfwd, sensitivity(), on every reactor, against central FD of a tight reference."""
from nlref import *
P=jnp.asarray(P0); names=M.parameters; print(names)
tight=SolverSettings(rtol=1e-9,atol=1e-12,integrator=IntegratorConfig(order=5))
def FD(f,x=P0):
    o=[]
    for i in range(len(x)):
        h=np.zeros(len(x)); h[i]=1e-3*x[i]
        g=lambda s:np.asarray(f(jnp.asarray(x+s*h)))
        o.append((8*(g(1)-g(-1))-(g(2)-g(-2)))/(12*h[i]))
    return np.stack(o,-1)
def rel(a,b): return float(np.abs(np.asarray(a)-b).max()/np.abs(b).max())
def F(**k): return SolverSettings(rtol=1e-7,atol=1e-10,diff=DifferentiationConfig(mode="forward",method="through_solve"),**k)
def Rv(**k): return SolverSettings(rtol=1e-7,atol=1e-10,**k)
y0=jnp.array([1.,0.,0.3]); te=jnp.array([2.,5.,9.,20.])
opts=[SensitivityConfig(),SensitivityConfig(shared_factor=False),SensitivityConfig(param_scale=1.0)]
def check(lab,mk,call,sens,conv=lambda s:s.C):
    f=lambda p,r:conv(call(r,p)); rt=mk(tight); J=FD(lambda p:f(p,rt))
    res={}
    for order in (3,5):
      for cj in ((order==3,) if lab in("disp","tanks") else ("auto",)):
        I=IntegratorConfig(order=order,colored_jacobian=cj)
        res[f"rev{order}{cj}"]=rel(jax.jacrev(lambda p:f(p,mk(Rv(integrator=I))))(P),J)
        res[f"fwd{order}{cj}"]=rel(jax.jacfwd(lambda p:f(p,mk(F(integrator=I))))(P),J)
        if sens:
            r=mk(Rv(integrator=I))
            for q,o in enumerate(opts if order==3 else opts[:1]):
                s,S=sens(r,P,[names[2],names[0],names[3]],o); res[f"S{order}{cj}{q}"]=rel(S,J[...,[2,0,3]])
            s,S=sens(r,P,[1],opts[0]); res[f"S1{order}"]=rel(S,J[...,[1]])
            assert rel(s.C,np.asarray(call(rt,P).C))<1e-6
    print(lab,"max",f"{max(res.values()):.2e}",{k:f"{v:.1e}" for k,v in res.items() if v>3e-6},flush=True)
c1=SpatialConditions.uniform(f=1.7)
if __name__=="__main__" and len(__import__("sys").argv)<2: check("batch",lambda s:BatchReactor(M,c1,settings=s),lambda r,p:r.solve(y0,(1.,20.),te,params=p),lambda r,p,n,o:r.solve_sensitivity(y0,(1.,20.),te,params=p,sens_params=n,options=o))
cv=SpatialConditions(fields={"f":jnp.array([0.,0.,5.,0.,1.,0.,0.,3.,0.])})
if __name__=="__main__" and len(__import__("sys").argv)<2: check("pfr",lambda s:PlugFlowReactor(M,cv,6,8.,.5,settings=s),lambda r,p:r.solve(y0,params=p),lambda r,p,n,o:r.solve_sensitivity(y0,params=p,sens_params=n,options=o))
tr=Track(t=jnp.linspace(3.,19.,9),fields={"f":cv.fields["f"]})
if __name__=="__main__" and len(__import__("sys").argv)<2: check("track",lambda s:ParticleTrackReactor(M,tr,n_save=6,settings=s),lambda r,p:r.solve(y0,params=p),None)
inl={"A":"1+step(t-3)-step(t-4)","B":"0.2*sin(t)**2","C":0.1}
D=lambda s:DispersedFlowReactor(M,c1,AxialGeometry(4.,6),1.,dispersion_number=.1,inlet=inl,settings=s)
if __name__=="__main__": check("disp",D,lambda r,p:r.solve(y0,(1.,20.),te,params=p),lambda r,p,n,o:r.solve_sensitivity(y0,(1.,20.),te,params=p,sens_params=n,options=o))
cT=SpatialConditions(fields={"f":jnp.array([1.,0.,2.,.5])})
if __name__=="__main__": check("tanks",lambda s:TanksInSeries(M,cT,4,5.,inlet=inl,settings=s),lambda r,p:r.solve(y0,(1.,20.),te,params=p),lambda r,p,n,o:r.solve_sensitivity(y0,(1.,20.),te,params=p,sens_params=n,options=o))
B=lambda s:BiofilmReactor(M,c1,n_layers=3,thickness=1e-3,area_per_volume=300.,diffusivity=2e-4,boundary_layer=1e-4,feed=jnp.array([1.,0.,0.]),dilution_rate=200.,settings=s)
if __name__=="__main__": check("biofilm",B,lambda r,p:r.solve(y0,(1.,20.),te,params=p),lambda r,p,n,o:r.solve_sensitivity(y0,(1.,20.),te,params=p,sens_params=n,options=o))
