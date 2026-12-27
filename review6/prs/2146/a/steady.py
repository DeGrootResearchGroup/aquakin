"""Steady states and their derivatives with a constant feed. RIGHT: a 400-d solve (its final state), and central differences of it. (A full tank with nothing entering keeps any concentration, so only its level and what is downstream are compared.)"""
from st2 import *
from aquakin.plant import plant as _p
def cfeed(): return InfluentExpression(m,Q="q0",composition={"A":5.},constants={"q0":100.})
def ctl(sp=30.,gain=8.,bias=40.,V=50.):
    p=Plant("p",time_unit="s"); p.add_unit(MixerUnit("in",["f","r"],m)); p.add_unit(CSTRUnit("t",m,volume=80.,input_port_names=["in"],conditions={"T":293.15})); p.add_unit(SetpointSplitter("sp",m,{"r":"40"},remainder_port="out")); p.add_unit(tank("st",V,f0=.5,level_setpoint=sp,level_gain=gain,output_flow_bias=bias)); p.add_unit(MixerUnit("mx",["o","b"],m)); p.add_influent("f",cfeed(),to="in.f"); p.connect("in","t"); p.connect("t","sp"); p.connect("sp.r","st.in"); p.connect("st.out","mx.o"); p.connect("st.bypass","mx.b"); p.connect("mx","in.r"); return p
def one(out,f0=.5,V=50.):
    p=Plant("p",time_unit="s"); p.add_unit(tank("st",V,out,f0)); p.add_influent("f",cfeed(),to="st.in"); down(p,"st"); return p
def ser():
    p=Plant("p",time_unit="s"); p.add_unit(tank("s1",60.,60.,.5)); p.add_unit(tank("s2",80.,40.,.5)); p.add_unit(MixerUnit("m1",["o","b"],m)); p.add_influent("f",cfeed(),to="s1.in"); p.connect("s1.out","m1.o"); p.connect("s1.bypass","m1.b"); p.connect("m1","s2.in"); down(p,"s2"); return p
for lab,p,names,outs in (("full",one(40.),["st.volume","st.output_flow","f.q0"],[("st","V"),("down","A")]),("full, started above",one(40.,1.),["st.volume","f.q0"],[("st","V"),("down","A")]),("drained",one(150.),["st.volume","st.output_flow","f.q0"],[("st","V"),("st","A"),("down","A")]),("two in series",ser(),["s1.volume","s2.volume","f.q0"],[("s1","V"),("s2","V"),("down","A")]),("controlled in a loop",ctl(),["st.level_setpoint","st.level_gain","st.level_setpoint","f.q0"],[("st","V"),("st","A"),("t","A")]),("controlled, setpoint above full",ctl(60.,2.,45.),["st.volume","st.level_gain","f.q0"],[("st","V"),("t","A")])):
    v=p.default_parameters(); p.initial_state(); lay=p._state_layout; ox=jnp.array([lay[u][0]+(2 if s=="V" else m.species_index[s]) for u,s in outs]); L=lambda q:np.asarray(p.solve((0,400.),jnp.array([400.]),params=q,rtol=1e-10,atol=1e-11).state[-1,ox])
    try: z=p.steady_state(v); print("==",TREE,lab,"steady",np.asarray(z.state)[ox],"long run",L(v),"converged",bool(z.converged),flush=True)
    except Exception as e: print("==",TREE,lab,type(e).__name__,str(e)[:200]); continue
    for n in names:
        i=p.parameter_index(n); h=1e-4*float(v[i]); R=(L(v.at[i].add(h))-L(v.at[i].add(-h)))/2/h; o=[]
        for r,J in(("rev",jax.jacrev),("fwd",jax.jacfwd)):
            try: g=np.asarray(J(lambda x:p.steady_state(v.at[i].set(x)).state[ox])(v[i])); o.append(f"{r} {np.round(g,5)}"+("" if np.abs(g-R).max()<=2e-3*max(np.abs(R).max(),1e-3) else "  <<<<"))
            except Exception as e: o.append(f"{r} {type(e).__name__} {str(e)[:120]}")
        print(f"  d/d {n:18} RIGHT {np.round(R,5)} | "+" | ".join(o),flush=True)
