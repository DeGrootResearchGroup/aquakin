import sys,warnings,time; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np; from aquakin import *; from aquakin.plant import *
TREE=aquakin.__file__.split('/')[-3]; print(TREE); I=IntegratorConfig; DC=DifferentiationConfig
m=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/2146b/tests/fixtures/simple_model.yaml'); pi2="2*pi"
def down(p,src,n="down",V=50.):
    p.add_unit(MixerUnit("mx",["o","b"],m)); p.add_unit(CSTRUnit(n,m,volume=V,input_port_names=["in"],conditions={"T":293.15})); p.connect(src+".out","mx.o"); p.connect(src+".bypass","mx.b"); p.connect("mx",n)
def feed(amp=.0,q0=100.): return InfluentExpression(m,Q="q0*(1+amp*sin(2*pi*t))",composition={"A":"5+2*cos(2*pi*t)"},constants={"amp":amp,"q0":q0})
def tank(n="st",V=100.,out=100.,f0=.5,**k): return StorageTank(n,m,volume=V,output_flow=out,initial_fraction=f0,size_parameters=True,**k) if "level_setpoint" not in k else StorageTank(n,m,volume=V,initial_fraction=f0,size_parameters=True,**k)
def base(V=60.,out=100.,amp=.6,f0=.5,**k):
    p=Plant("p",time_unit="s"); p.add_unit(tank("st",V,out,f0,**k)); p.add_influent("f",feed(amp),to="st.in"); down(p,"st"); return p
def two(V1=60.,V2=80.):
    p=Plant("p",time_unit="s"); p.add_unit(tank("s1",V1,60.,.5)); p.add_unit(tank("s2",V2,40.,.5)); p.add_unit(MixerUnit("m1",["o","b"],m)); p.add_influent("f",feed(.1),to="s1.in"); p.connect("s1.out","m1.o"); p.connect("s1.bypass","m1.b"); p.connect("m1","s2.in"); down(p,"s2"); return p
def loop():
    p=Plant("p",time_unit="s"); p.add_unit(MixerUnit("in",["f","r"],m)); p.add_unit(CSTRUnit("t",m,volume=80.,input_port_names=["in"],conditions={"T":293.15})); p.add_unit(SetpointSplitter("sp",m,{"r":"40+20*sin(2*pi*t)"},remainder_port="out")); p.add_unit(tank("st",50.,f0=.5,level_setpoint=30.,level_gain=8.,output_flow_bias=40.)); p.add_unit(MixerUnit("mx",["o","b"],m)); p.add_influent("f",feed(.3),to="in.f"); p.connect("in","t"); p.connect("t","sp"); p.connect("sp.r","st.in"); p.connect("st.out","mx.o"); p.connect("st.bypass","mx.b"); p.connect("mx","in.r"); return p
def fd(f,v,ix,h):   # central, Richardson with h and h/2 ; also the two one-sided slopes
    d=lambda h:(f(v.at[ix].add(h))-f(v.at[ix].add(-h)))/2/h
    a,b=np.asarray(d(h)),np.asarray(d(h/2)); f0=np.asarray(f(v)); up=(np.asarray(f(v.at[ix].add(h/2)))-f0)/(h/2); dn=(f0-np.asarray(f(v.at[ix].add(-h/2))))/(h/2); return b,a,dn,up
ROUTES=[("stable",DC(),jax.jacrev),("through",DC(method="through_solve"),jax.jacrev),("forward",DC(mode="forward",method="through_solve"),jax.jacfwd)]
def check(l,p,T,names,outs,routes=ROUTES,sens=True,y0=None,rtol=1e-7,steady=False,h=1e-4):
    v=p.default_parameters(); p.initial_state(); nm=p.parameter_names(); lay=p._state_layout; ox=[]
    for u,s in outs: o,_=lay[u]; ox.append(o+(2 if s=="V" else m.species_index[s]))
    ox=jnp.array(ox); kw={} if y0 is None else dict(y0=y0); F=lambda q,r=1e-10,**k:p.solve((0,T),jnp.array([T]),params=q,rtol=r,atol=1e-3*r*100,**kw,**k).state[-1,ox]
    print(f"== {l}: at T={T} {dict(zip([u+'.'+s for u,s in outs],np.round(np.asarray(F(v)),5).tolist()))}",flush=True)
    for n in names:
        ix=p.parameter_index(n); b,a,dn,up=fd(F,v,ix,h*max(abs(float(v[ix])),.1)); r5=lambda x:np.array2string(np.asarray(x),precision=5,suppress_small=True)
        note="" if np.allclose(a,b,rtol=2e-3,atol=1e-4) else f"  (difference not settled: {r5(a)}; one-sided {r5(dn)} {r5(up)})"
        print(f"  d/d {n:14s} RIGHT {r5(b)}{note}")
        def one(rl,g):
            try: g=np.asarray(g()); bad=np.abs(g-b).max()>3e-3*max(np.abs(b).max(),1e-3) or not np.isfinite(g).all(); print(f"      {rl:22s} GOT {r5(g)}{'   <<<<' if bad else ''}",flush=True)
            except Exception as e: print(f"      {rl:22s} RAISED {type(e).__name__} {str(e)[:160]}".replace("\n"," "),flush=True)
        for rl,d,J in routes: one(rl,lambda:J(lambda x:F(v.at[ix].set(x),rtol,diff=d))(v[ix]))
        if sens:
            for c in ("staggered","simultaneous"): one("sens "+c,lambda:np.asarray(p.solve_sensitivity(v,[n] if not n.endswith(("volume","output_flow","setpoint","gain","bias")) else [],operating=[n] if n.endswith(("volume","output_flow","setpoint","gain","bias")) else None,t_span=(0,T),settings=PlantSensitivitySettings(rtol=rtol,corrector=c),**kw)[2])[-1][ox,0])
