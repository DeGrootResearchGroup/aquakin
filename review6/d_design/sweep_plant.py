from common import *
from aquakin.plant import *
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.influent import InfluentSeries
m=load(CHAIN); Qf=10.; QR=15.; V1,V2=100.,60.; Cf=np.array([2.,.1,.05])
def build(Q=Qf,Cin=Cf):
    p=Plant("p",time_unit="s")
    p.add_unit(CSTRUnit(name="t1",model=m,volume=V1,input_port_names=["fresh","rec"],conditions={"T":293.15}))
    p.add_unit(CSTRUnit(name="t2",model=m,volume=V2,input_port_names=["inlet"],conditions={"T":300.0}))
    p.add_unit(SetpointSplitter("split",m,{"back":QR},remainder_port="out"))
    p.connect("t1","t2.inlet"); p.connect("t2","split"); p.connect("split.back","t1.rec")
    p.add_influent("feed",InfluentSeries(t=jnp.array([0.,1e5]),Q=jnp.array([Q,Q]),C=jnp.stack([jnp.asarray(Cin)]*2),model=m),to="t1.fresh"); return p
P=build(); print(P.parameter_names()); print(P.list_streams())
KN=["chain3.r1.k1","chain3.r2.k2","chain3.r3.s"]; RN=[n for n in P.parameter_names() if "back" in n][0]
# th = k1,k2,s,QR,qscale,ascale
def sysm(th,Q=Qf,C=Cf):
    k1,k2,s,qr,qs,as_=th; Q=Q*qs; c=np.array(C,dtype=complex); c[0]=c[0]*as_
    def K(T): a=k1*np.exp(.05*(T-293.15)); return np.array([[-(a+s),0,0],[a,-k2,0],[s,k2,0]],dtype=complex)
    I=np.eye(3); M=np.zeros((6,6),complex); M[:3,:3]=K(293.15)-I*(Q+qr)/V1; M[:3,3:]=I*qr/V1; M[3:,:3]=I*(Q+qr)/V2; M[3:,3:]=K(300.)-I*(Q+qr)/V2
    return M,np.r_[c*Q/V1,np.zeros(3)]
def traj(th,y0,t,**k):
    M,b=sysm(th,**k); A=np.zeros((7,7),complex); A[:6,:6]=M; A[:6,6]=b
    return np.array([(sl.expm(A*tt)@np.r_[np.asarray(y0,complex),1])[:6] for tt in t])
def ss(th,**k): M,b=sysm(th,**k); return np.linalg.solve(M,-b)
th0=np.array([.3,.12,.2,QR,1.,1.])
def jac(f,x):
    x=np.asarray(x,float); return np.stack([np.asarray(f(x+1e-20j*np.eye(len(x))[i])).imag/1e-20 for i in range(len(x))],-1)
par=np.array(P.default_parameters()); pj=jnp.asarray(par)
off=P.initial_state(); y00=np.array([1.,.3,.2,.5,.5,.1]); print("ndof",off.shape,np.asarray(off))
def chk(nm,g,r):
    g=np.asarray(g);r=np.asarray(r); s=np.abs(r).max(); print(f"{nm:70s} max err {np.abs(g-r).max()/s:.1e}", "BAD" if np.abs(g-r).max()/s>1e-4 else "",flush=True)
# steady state
yss=np.asarray(P.steady_state(pj).state); chk("steady state",yss,ss(th0).real)
ops=[{"kind":"influent_flow","port":"feed"},{"kind":"influent_concentration","port":"feed","species":"A"}]
G=lambda y: np.array([y[3]+.5*y[4],y[0]*y[5],y[1]]); Gj=lambda y: jnp.array([y[3]+.5*y[4],y[0]*y[5],y[1]])
for md in("forward","reverse","auto"):
    for el in(False,True):
        S=P.steady_state_sensitivity(pj,output_fn=Gj,wrt=KN+[RN],operating=ops,mode=md,elasticity=el)
        r=jac(lambda th:G(ss(th)),th0); 
        if el: r=r*th0/G(ss(th0).real)[:,None]
        chk(f"steady_state_sensitivity {md} elasticity={el}",S,r)
chk("  no output_fn, scalar",P.steady_state_sensitivity(pj,wrt=KN),jac(lambda t:ss(np.r_[t,th0[3:]]),th0[:3]))
# dynamic
t=np.array([1.,3.,7.,15.,40.]); od=lambda sol: jnp.concatenate([sol.C_named("t2","B"),sol.plant.stream(sol,"split.out").C_named("A")*sol.plant.stream(sol,"split.out").Q, jnp.atleast_1d(jnp.mean(sol.C_named("t1","A")*sol.plant.stream(sol,"split.back").Q))])
def odr(th,y0=y00):
    Y=traj(th,y0,t); return np.concatenate([Y[:,4],Y[:,3]*Qf*th[4],[np.mean(Y[:,0]*th[3])]])
for md in("forward","reverse"):
    op=ops if md=="forward" else None; n=6 if md=="forward" else 4
    for el in(0,1):
        S=P.dynamic_sensitivity(pj,output_fn=od,t_span=(0.,40.),t_eval=jnp.asarray(t),wrt=KN+[RN],operating=op,mode=md,y0=jnp.asarray(y00),elasticity=bool(el),rtol=1e-8)
        r=jac(odr,th0)[:,:n]; 
        if el: r=r*th0[:n]/odr(th0).real[:,None]
        chk(f"dynamic_sensitivity {md} elasticity={el}",S,r)
# Fisher
obs=[("t1",["A","B"]),PlantObservable("split.out",("C","Q")),("t2",[Measure("sum",{"A":1.,"C":.5})])]
def ob(Y,th): return np.stack([Y[:,0],Y[:,1],Y[:,5],np.full(len(Y),Qf*th[4],complex),Y[:,3]+.5*Y[:,5]],1)
y1=yss; t2=np.array([2.,20.])
P2=build(20.,np.array([1.,0,.3]))
free=[KN[1],KN[0],RN]; tr={KN[1]:"positive_log",KN[2]:"none",RN:"positive_log"}
from aquakin import FreeICConfig,PriorConfig
rng=np.random.default_rng(0)
for multi in(0,1):
  for ic in("no","pools","total"):
    for rel in(0,1):
      for md in("forward","reverse"):
        y0s=[y00,y1]; ts=[t,t2]; Ps=[P,P2]
        if not multi: y0s,ts,Ps=y0s[:1],ts[:1],Ps[:1]
        icn=["t1.B","t2.A"]; ii=[1,3]
        fic=None if ic=="no" else FreeICConfig(icn,fixed_total=ic=="total",prior_log_std=.4)
        sig=np.array([.05,.02,.03,.5,.04]); masks=[rng.random((len(x),5))<.8 for x in ts]
        kw=dict(relative_sigma=True,sigma_floor=.03) if rel else {}
        pr=PriorConfig(extra={KN[1]:(.1,.01),RN:(14.,3.)})
        opt=dict(sensitivity_options=dict(rtol=1e-8)) if md=="forward" else dict(integrator=aquakin.IntegratorConfig()) 
        F=plant_fisher_information(Ps if multi else P,obs,[jnp.asarray(x) for x in ts] if multi else jnp.asarray(t),free,sigma=[sig,2*sig] if multi else sig,mask=masks if multi else masks[0],y0=[jnp.asarray(y) for y in y0s] if multi else jnp.asarray(y00),params=pj,transforms=tr,priors=pr,free_ic=fic,mode=md,**kw,**opt)
        k={"no":0,"pools":2,"total":1}[ic]; nr=len(ts); u0=[np.log(.12),np.log(.3),np.log(QR)]
        for y in y0s: u0+= [] if k==0 else list(np.log(y[ii])) if k==2 else [np.log(y[3]/y[1])]
        def rows(u):
            th=th0.astype(complex); th[1]=np.exp(u[0]);th[0]=np.exp(u[1]);th[3]=np.exp(u[2]); out=[]
            for r in range(nr):
                y=y0s[r].astype(complex); z=u[3+r*k:3+(r+1)*k]
                if k==2: y[ii]=np.exp(z)
                if k==1: w=np.array([1,np.exp(z[0])]); y[ii]=w/w.sum()*y0s[r][ii].sum()
                kk=dict(Q=20.,C=np.array([1.,0,.3])) if r else {}
                Y=traj(th,y,ts[r],**kk); o=ob(Y,th); 
                if r: o[:,3]*=2
                y_=o.real; s=np.broadcast_to(sig*(r+1),y_.shape); s=np.maximum(s*abs(y_),.03) if rel else s
                out.append(np.where(masks[r],o/s,0).ravel())
            return np.concatenate(out)
        J=jac(rows,u0); H=J.T@J; H[0,0]+=(.12/.01)**2; H[1,1]+=(.3/.05)**2; H[2,2]+=(QR/3)**2
        for q in range(3,len(u0)): H[q,q]+=1/.4**2
        d=np.sqrt(np.diag(H)); chk(f"fisher multi={multi} ic={ic} rel={rel} {md}",F.matrix/np.outer(d,d),H/np.outer(d,d))
# ranking = own criterion
sets=[SensorSet([("t1",["A","B"])],.05),SensorSet([("split.out",["C","Q"]),("t2",[Measure("sum",{"A":1.,"C":.5})])],[.03,.5,.04],relative_sigma=True,sigma_floor=.02),SensorSet([("t2",["A"])],50.,sigma_units={"A":"ug/L"})]
base=SensorSet([("t1",["C"])],.1); dr=np.stack([par,par*1.1]); 
for c in("D","A","E","modified_E"):
    rk=plant_rank_sensor_sets(P,sets,jnp.asarray(t),free,base=base,criterion=c,y0=jnp.asarray(y00),transforms=tr,param_draws=jnp.asarray(dr),free_ic=FreeICConfig(["t1.B"]),subset=free[:2])
    def one(ss_,p): return plant_fisher_information(P,ss_.observables,jnp.asarray(t),free,sigma=NoiseConfig(ss_.sigma,ss_.relative_sigma,ss_.sigma_floor,ss_.sigma_units),y0=jnp.asarray(y00),params=jnp.asarray(p),transforms=tr,free_ic=FreeICConfig(["t1.B"]))
    ref=[]
    for s in sets:
        ref.append(np.mean([aquakin.design_criterion(one(s,p).matrix+one(base,p).matrix,c,subset=free[:2],names=one(s,p).names) for p in dr]))
    chk("rank "+c+str([x.index for x in rk]),[next(x.value for x in rk if x.index==i) for i in range(3)],ref)
