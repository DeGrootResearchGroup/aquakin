exec(open("2062/n/h.py").read()); which=sys.argv[2]
def short(a,kla=240.,strip=S1): 
    return SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("a",a,kla=kla),SBRPhase("wait",.1-a,mixed=True),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=Cc,feed="storage",storage_volume=600.,input_port="in",oxygen_species=ox(m),aeration=SBRAeration(stripped=strip))
T=2.
if which=="long": u=mk("r")
if which=="burst": u=short(.0125)
if which=="weak": u=mk("r",kla=60.)
p=Plant("p",time_unit="d"); p.add_unit(u); fd(p,"r.in"); N=int(T*2880)
s=p.solve((0,T),t_eval=jnp.linspace(0,T,N+1),rtol=1e-8,balance=True); R=ev(p,s).carbon.direct_n2o
f=dataclasses.replace(s,boundary_flux=None); print("fine",ev(p,f).carbon.direct_n2o,"integral",R)
def cut(i,sw=True): return dataclasses.replace(f,t=f.t[i],state=f.state[i],**({} if sw else {"switch_states":None}))
exec(open("2062/n/cure.py").read()); nn._rests_on_spacing=curef("clock")
miss=false=0; tot=0; worst=(0,)
rng=np.random.default_rng(1)
for sp in (720,360,240,144,120,90,72,60,45,36,30,24,20,15,10,5):   # 30 s steps
    row=[]
    for off in sorted({int(x) for x in np.linspace(0,sp,6,endpoint=False)}):
        i=np.unique(np.r_[0,np.arange(off,N+1,sp),N]); e=ev(p,cut(i)); d=e.carbon.direct_n2o/R-1; n=note(e); tot+=1; row.append(f"{d:+.0%}{'n' if n else '-'}")
        if abs(d)>.1 and not n: print("   MISS",sp*.5,off,f"{d:+.1%}",end=" ");
        if abs(d)>.1 and not n: miss+=1; worst=max(worst,(abs(d),sp*.5,off))
        if abs(d)<.03 and n: false+=1
    e=ev(p,cut(np.unique(np.r_[np.arange(0,N+1,sp),N]),False)); print(f"every {sp*.5:5.1f} min",row,"| no switch states",f"{e.carbon.direct_n2o/R-1:+.0%}",note(e),any("phase" in x for x in e.notes),flush=True)
for k in range(20):
    i=np.unique(np.r_[0,rng.integers(0,N,rng.integers(10,300)),N]); e=ev(p,cut(i)); d=e.carbon.direct_n2o/R-1; n=note(e); tot+=1
    if abs(d)>.1 and not n: print("   MISS random",i.size,f"{d:+.1%}")
    if abs(d)>.1 and not n: miss+=1; worst=max(worst,(abs(d),"random",len(i)))
    if abs(d)<.03 and n: false+=1
print(which,"cases",tot,"error>10% with no note",miss,"worst",worst,"error<3% with a note",false)
t0=time.time()
from aquakin.plant import n2o as nn
sol=cut(np.arange(0,N+1,1)); a=time.time(); ev(p,sol); b=time.time(); 
from aquakin.plant.phase_switches import split_if_resolved
q,_=split_if_resolved(p,sol); c=time.time(); nn._rests_on_spacing(p,q,np.asarray(q.t)); print("evaluate s",round(b-a,3),"note's cost s",round(time.time()-c,4))
