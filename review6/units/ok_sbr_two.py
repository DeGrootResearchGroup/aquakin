"""Two storage-fed SBRs with unequal cycles, waste phases, Interface and Layered settling. Water, tracer and COD balances by hand
from boundary flows on a dense grid cut at each phase switch; then the same from a coarse save (mass_balance, evaluate)."""
from common import *
import sys
m=tiny(k=2.0,kh=0.5)
def sbr(n,per,st,org):
    f=per/0.25
    ph=[SBRPhase("fill",0.05*f,feed=True),SBRPhase("react",0.08*f,mixed=True),SBRPhase("settle",0.04*f,settle=True),SBRPhase("decant",0.05*f,decant=True),SBRPhase("waste",0.01*f,waste=True),SBRPhase("idle",0.02*f)]
    return SBRUnit(n,m,ph,full_volume=1000.,feed_flow=400/(0.05*f),decant_flow=380/(0.05*f),waste_flow=20/(.01*f),settling=st,feed="storage",storage_volume=500.,cycle_origin=org,initial_fraction=.5,conditions={"T":293.15})
def build():
    p=Plant("p",time_unit="d")
    p.add_unit(RatioSplitter("sp",m,{"a":0.55,"b":0.45}))
    p.add_unit(sbr("s1",0.25,InterfaceSettling(v_settle=40.,area=200.),0.0)); p.add_unit(sbr("s2",0.31,LayeredSettling(n_layers=6,v_settle=40.,area=200.),0.07))
    p.add_unit(MixerUnit("mx",["a","b"],m)); p.add_unit(StorageTank("eq",m,volume=600.,output_flow=2600.,full_fraction=.95)); 
    p.connect("sp.a","s1.feed");p.connect("sp.b","s2.feed");p.connect("s1.effluent","mx.a");p.connect("s2.effluent","mx.b");p.connect("mx.out","eq.in")
    p.add_influent("in",InfluentExpression(m,Q="2600*(1+0.4*sin(2*pi*t))",composition={"A":"100+50*sin(2*pi*t)","X":200.,"SI":"30*step(t-1)","XI":"30*step(t-1)"}),to="sp.in")
    return p
p=build(); print(p.check())
T=3.0
from aquakin.plant.phase_switches import switches_in,split_at_switches
sw=switches_in(p,0,T); 
g=np.unique(np.concatenate([np.linspace(0,T,6001),[1.0,1.0+1e-9]]+[[x-1e-9,x+1e-9] for x in sw if x<T]))
g=g[(g>=0)&(g<=T)]
s=p.solve((0.,T),t_eval=jnp.asarray(g),rtol=1e-8,atol=1e-8)
c=p.solve((0.,T),t_eval=jnp.linspace(0,T,31),rtol=1e-8,atol=1e-8)
t=np.asarray(s.t)
outs=["s1.waste","s2.waste","s1.overflow","s2.overflow","eq.out","eq.bypass"]
st={o:p.stream(s,o) for o in outs}
Qi=2600*(1+.4*np.sin(2*np.pi*t)); vin=np.trapezoid(Qi,t)
vout=sum(np.trapezoid(np.asarray(x.Q),t) for x in st.values())
def inv(sol,i):
    y=np.asarray(sol.state)[[0,-1]]; tot=0
    r=[]
    for row in y:
        sbu=p.states_by_unit(jnp.asarray(row)); v=0
        for n in("s1","s2"):
            u=np.asarray(sbu[n]); a=u[5]; b=u[-1]
            v+= (a+b) if i is None else (a*u[:5][i].sum()+b*u[-6:-1][i].sum())
        u=np.asarray(sbu["eq"]); v+= u[-1] if i is None else u[-1]*u[:5][i].sum()
        r.append(v)
    return r[1]-r[0]
print("water GOT in-out-acc",vin-vout-inv(s,None),"of",vin)
Ci={"COD":(np.array([0,1,2]),lambda t:300+50*np.sin(2*np.pi*t)),"SI":(np.array([4]),lambda t:30.*(t>=1.0000000005)),"XI":(np.array([3]),lambda t:30.*(t>=1.0000000005))}
for k,(i,f) in Ci.items():
    a=np.trapezoid(Qi*f(t),t); b=sum(np.trapezoid(np.asarray(x.Q)*np.asarray(x.C)[:,i].sum(1),t) for x in st.values())
    print(k,"GOT in-out-acc",a-b-inv(s,i),"of",a)
print(p.mass_balance(s).summary()); print(p.mass_balance(c).summary())
b=p.solve((0.,T),t_eval=jnp.linspace(0,T,31),rtol=1e-8,atol=1e-8,balance=True); print(p.mass_balance(b).summary())
print({o:(float(np.trapezoid(np.asarray(st[o].Q),t))) for o in outs})
# clarity closed form in s1: check decant multiplier at start of a decant
