"""SBR: (1) third-day cycle started at t=730.1 mid-phase; restart = one solve; V closed form. (2) steady_state / evaluate coarse vs fine. (3) decant clarity closed form."""
from common import *
m=tiny(k=2.0,kh=0.5)
per=1/3
def mk(st,k=(2.,.5),v=30.,**kw):
    m=tiny(*k)
    ph=[SBRPhase("fill",.08,feed=True),SBRPhase("react",.1,mixed=True),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("waste",.01,waste=True),SBRPhase("idle",per-.29)]
    p=Plant("p",time_unit="d")
    p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,feed_flow=None,decant_flow=280/.05,waste_flow=20/.01,settling=st,feed="continuous",initial_fraction=.5,conditions={"T":293.15}))
    p.add_influent("in",InfluentExpression(m,Q=900.,composition={"A":100.,"X":200.}),to="s.feed"); return p,m
p,m=mk(InterfaceSettling(v_settle=30.,area=200.))
t0,t1=730.1,732.35; g=jnp.linspace(t0,t1,2251)
s=p.solve((t0,t1),t_eval=g,rtol=1e-8,atol=1e-8); V=np.asarray(s.state)[:,5]
u=p.units["s"]; fine=np.linspace(t0,t1,2250001); idx=np.asarray(jax.vmap(u._phase_index)(jnp.asarray(fine))); net=900-np.where(idx==3,5600.,0)-np.where(idx==4,2000.,0)
Vc=500+np.concatenate([[0],np.cumsum(.5*(net[1:]+net[:-1])*np.diff(fine))])
print("V err GOT",np.abs(V-np.interp(np.asarray(g),fine,Vc)).max(),"RIGHT ~0")
a=p.solve((t0,731.0),rtol=1e-8,atol=1e-8); b=p.solve((731.0,t1),y0=a.state[-1] if a.state.ndim>1 else a.state,rtol=1e-8,atol=1e-8)
print("restart GOT",np.asarray(b.state)[-1][:8],"RIGHT",np.asarray(s.state)[-1][:8])
for n in (12,60,2251):
    c=p.solve((t0,t1),t_eval=jnp.linspace(t0,t1,n),rtol=1e-8,atol=1e-8); print(n,[l for l in p.mass_balance(c).summary().splitlines()[2:3]])
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r=p.steady_state(); print("steady_state returned",np.asarray(r.state)[:6],[str(x.message)[:200] for x in w])
except Exception as e: print("steady_state raised",type(e).__name__,str(e)[:200])
# clarity: no reaction, no feed in settle (Q=0) -> 2-zone closed form
for nm,st in (("interface",InterfaceSettling(v_settle=30.,area=200.)),("layered",LayeredSettling(n_layers=4,v_settle=30.,area=200.))):
    p,m=mk(st,(0.,0.)); p.influents
    q=Plant("q",time_unit="d"); ph=[SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("waste",.01,waste=True),SBRPhase("idle",.89)]
    q.add_unit(SBRUnit("s",m,ph,full_volume=1000.,feed_flow=None,decant_flow=300/.05,waste_flow=20/.01,settling=st,feed="continuous",initial_fraction=1.,conditions={"T":293.15},initial_concentrations=jnp.array([0,0,1000.,0,0])))
    q.add_influent("in",InfluentExpression(m,Q=0.,composition={"A":100.}),to="s.feed")
    g=np.unique(np.concatenate([np.linspace(0,.11,1101),[.05-1e-12,.1-1e-12,.11-1e-12,.05+1e-12,.1+1e-12]])); s=q.solve((0.,.11),t_eval=jnp.asarray(g),rtol=1e-9,atol=1e-9)
    e=q.stream(s,"s.effluent");w=q.stream(s,"s.waste"); de=np.trapezoid(np.asarray(e.Q)*np.asarray(e.C)[:,2],g); dw=np.trapezoid(np.asarray(w.Q)*np.asarray(w.C)[:,2],g)
    if nm=="interface":
        c=1-np.exp(-30*.05/5.); cap=1000*(1-c); # zone conc = (1-c)*1000 ; clear zone vol c*1000
        zone=c*1000; Xz=1000*(1-c); Xb=(1e6-zone*Xz)/(1000-zone)
        dec=min(300,zone); R=dec*Xz+ (300-dec)*Xb
        left=700; zl=zone-dec; bulk=(1e6-R)/700; Xw=min(Xb,3*bulk) if zl>0 else bulk
        print("interface c",c,"decant solids GOT",de,"RIGHT",R,"waste GOT",dw,"RIGHT",20*Xw)
    else:
        kk=30/(5/4.); T=.05; r=np.ones(4); N=200000
        for _ in range(2000):
            f=kk*r; f[-1]=0; r=r+T/2000*(np.concatenate([[0],f[:-1]])-f)
        print("layered profile GOT",np.asarray(s.state)[np.searchsorted(g,.05)][6:10],"RIGHT",r,"decant solids GOT",de,"top layer 250 m3 + 50 m3 of 2nd (no numerical mixing) =",250*1000*r[0]+50*1000*r[1])
