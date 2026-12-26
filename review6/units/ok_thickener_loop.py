"""Thickener whose reject recycles (its real split depends on TSS; flow_outputs uses a nominal 2 %). RIGHT: water and solids conserved by hand each instant."""
from common import *
m=tiny(0.,0.)
def go(nom,storage=False):
    p=Plant("p",time_unit="d")
    p.add_unit(CSTRUnit("t",m,500.,["in","ras","rej"],conditions={"T":293.15}))
    p.add_unit(IdealClarifier("c",m,underflow_Q=1000.,particulate_species=["X","XI"])); p.add_unit(SetpointSplitter("sp",m,{"waste":100.},"ras"))
    p.add_unit(IdealThickener("th",m,target_tss_percent=2.,settling_species=("X","XI"),tss_species=("X","XI"),nominal_underflow_fraction=nom))
    for a,b in(("t.out","c.inlet"),("c.underflow","sp.in"),("sp.ras","t.ras"),("sp.waste","th.inlet")): p.connect(a,b)
    if storage:
        p.add_unit(StorageTank("st",m,volume=200.,output_flow="x" if 0 else 60.)); p.add_unit(MixerUnit("mx",["a","b"],m)); p.connect("th.overflow","st.in"); p.connect("st.out","mx.a"); p.connect("st.bypass","mx.b"); p.connect("mx.out","t.rej")
    else: p.connect("th.overflow","t.rej")
    p.add_influent("in",InfluentExpression(m,Q="1000*(1+.5*sin(2*pi*t))",composition={"A":100.,"X":"200+100*sin(2*pi*t)"}),to="t.in")
    g=np.linspace(0,3,6001); s=p.solve((0.,3.),t_eval=jnp.asarray(g),rtol=1e-8,atol=1e-8); st=[p.stream(s,k) for k in("c.overflow","th.underflow")]
    Q=1000*(1+.5*np.sin(2*np.pi*g)); y=np.asarray(s.state); dq=Q-sum(np.asarray(x.Q) for x in st)
    held=500*(y[-1,2]-y[0,2]); 
    if storage: dq=dq*0+np.trapezoid(Q-sum(np.asarray(x.Q) for x in st),g)-(y[-1,10]-y[0,10]); held+=y[-1,10]*y[-1,7]-y[0,10]*y[0,7]
    a=np.trapezoid(Q*(200+100*np.sin(2*np.pi*g)),g); b=sum(np.trapezoid(np.asarray(x.Q)*np.asarray(x.C)[:,2],g) for x in st)
    print("nominal",nom,"storage",storage,"GOT max water residual",np.abs(dq).max(),"X rel closure",(a-b-held)/a,"under Q",np.asarray(st[1].Q)[-1])
go(.02);go(.3);go(.02,True)
