"""Plant fits on closed-form tanks: recovery, sigma vs (J'WJ)^-1 by hand, several experiments, uneven/missing data, t_span, orderings."""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.mixer import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
def pl2():
    p=Plant("p",time_unit="s")
    p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in","r"],conditions={"T":293.15},aeration=Aeration(species="A",kla=.05,do_sat=2.)))
    p.add_unit(CSTRUnit(name="u",model=m,volume=50.,input_port_names=["in"],conditions={"T":293.15}))
    p.add_unit(RatioSplitter(name="s",model=m,output_port_ratios={"r":.4,"o":.6})); p.connect("t.out","u.in"); p.connect("u.out","s.in"); p.connect("s.r","t.r")
    p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in"); p.register_stream("effluent","s.o"); return p
p=pl2(); K="simple_decay.A_to_B.k"; free=[K,"t.kla"]; true=p.parameter_values({K:.13,"t.kla":.08}); ix=jnp.asarray([p.parameter_index(n) for n in free])
obs=[PlantObservable("effluent",("A","B")),PlantObservable("t",("A",))]; sig=np.array([.01,.02,.005])
def model(q,t,y0,span): 
    s=p.solve(span,t_eval=jnp.asarray(t),params=q,y0=y0,rtol=1e-10); a=p.stream(s,"s.o"); b=p.stream(s,"t.out")
    return np.stack([a.C[:,0],a.C[:,1],b.C[:,0]],1)
y1=p.initial_state(); y2=y1.at[0].set(2.).at[1].set(.3)
T1=[.5,1.,4.,4.1,20.]; T2=[2.,3.,30.]
rng=np.random.default_rng(1)
D1=model(true,T1,y1,(0.,20.)); D2=model(true,T2,y2,(0.,30.)); N1=D1+rng.normal(size=D1.shape)*sig; N2=D2+rng.normal(size=D2.shape)*sig; N1[1,2]=np.nan; N2[0,0]=np.nan
r=p.calibrate([D1,D2],[T1,T2],free,observables=obs,loss="nll",sigma=jnp.asarray(sig),y0=[y1,y2])
print("RIGHT [.13,.08] GOT",r.params_named)
r=p.calibrate([N1,N2],[T1,T2],free,observables=obs,loss="nll",sigma=jnp.asarray(sig),y0=[y1,y2],laplace=True)
q=r.params
def J(q):
    out=[]
    for i in ix:
        d=1e-4*float(q[i]); 
        out.append(np.concatenate([((model(q.at[i].add(d),t,y,s)-model(q.at[i].add(-d),t,y,s))/2/d/sig).ravel() for t,y,s in((T1,y1,(0.,20.)),(T2,y2,(0.,30.)))]))
    J=np.array(out).T; keep=~np.isnan(np.concatenate([N1.ravel(),N2.ravel()])); return J[keep]
Jh=J(q); C=np.linalg.inv(Jh.T@Jh)
from scipy.optimize import least_squares
res=lambda v:(lambda w:w[~np.isnan(w)])(np.concatenate([((model(p.default_parameters().at[ix].set(jnp.asarray(v)),t,y,s)-n)/sig).ravel() for t,y,s,n in((T1,y1,(0.,20.),N1),(T2,y2,(0.,30.),N2))]))
ls=least_squares(res,[.1,.05]); print("noisy fit RIGHT(scipy)",ls.x,"GOT",np.asarray(q[ix])," std RIGHT (hand)",np.sqrt(np.diag(C)))
print("GOT std",{k:v for k,v in vars(r).items() if "std" in k or "cov" in k})
fi=plant_fisher_information(p,obs,[jnp.asarray(T1),jnp.asarray(T2)],free,sigma=jnp.asarray(sig),y0=[y1,y2],params=q,mask=[~np.isnan(N1),~np.isnan(N2)],transforms={K:"none","t.kla":"none"})
print("fisher std GOT",fi.std()); 
fr=plant_fisher_information(p,obs,[jnp.asarray(T1),jnp.asarray(T2)],free,sigma=jnp.asarray(sig),y0=[y1,y2],params=q,mask=[~np.isnan(N1),~np.isnan(N2)],mode="reverse"); print("reverse",fr.std(),fr.transforms)
# late start
D3=model(true,[12.,13.,14.],y2,(10.,14.)); r3=p.calibrate(D3,[12.,13.,14.],free,observables=obs,loss="nll",sigma=jnp.asarray(sig),y0=y2,t_span=(10.,14.)); print("late t_span GOT",r3.params_named)
# time_unit min, observation in other order, free split
r4=p.calibrate(D1,np.asarray(T1)/60,free,observables=obs,loss="nll",sigma=jnp.asarray(sig),y0=y1,time_unit="min"); print("minutes GOT",r4.params_named)
# profile
g=np.linspace(float(q[ix[0]])-3*np.sqrt(C[0,0]),float(q[ix[0]])+3*np.sqrt(C[0,0]),7)
pr=plant_profile_likelihood(p,[N1,N2],[T1,T2],free,grid=g,profile_param=K,observables=obs,sigma=jnp.asarray(sig),y0=[y1,y2]); print("profile ci",pr.ci,"RIGHT ~",float(q[ix[0]])-1.96*np.sqrt(C[0,0]),float(q[ix[0]])+1.96*np.sqrt(C[0,0]))
# setpoint-type free: recycle ratio, and sensors ranking = own fisher
fr2=[K,"s.r"]
sets=[SensorSet([("t",["A"])],sigma=.005),SensorSet([("effluent",["A","B"])],sigma=[.01,.02]),SensorSet([("s.r",["Q"])],sigma=.5)]
rk=plant_rank_sensor_sets(p,sets,jnp.asarray(T1),fr2,y0=y1,base=SensorSet([("t",["B"])],sigma=.02))
def JJ(chan,s,wr):
    def g(q):
        so=p.solve((0.,20.),t_eval=jnp.asarray(T1),params=q,y0=y1,rtol=1e-10); return np.concatenate([np.asarray(p.stream(so,e).Q if c=="Q" else p.stream(so,e).C[:,"AB".index(c)])/ss for (e,c),ss in zip(chan,s)])
    d0=p.default_parameters(); out=[]
    for n in wr:
        i=p.parameter_index(n); d=1e-4*float(d0[i]); out.append((g(d0.at[i].add(d))-g(d0.at[i].add(-d)))/2/d*(float(d0[i]) if fi.transforms and TR[n]=="positive_log" else 1))
    return np.array(out).T
fx=plant_fisher_information(p,[("t",["A"])],jnp.asarray(T1),fr2,sigma=.005,y0=y1); TR=dict(zip(fr2,fx.transforms)); print(TR)
B=JJ([("t.out","B")],[.02],fr2)
for i,(c,s) in enumerate((([("t.out","A")],[.005]),([("s.o","A"),("s.o","B")],[.01,.02]),([("s.r","Q")],[.5]))):
    A=np.vstack([JJ(c,s,fr2),B]); print("rank set",i,"RIGHT D (logdet)",np.linalg.slogdet(A.T@A)[1],"GOT",[x.value for x in rk if x.index==i])
