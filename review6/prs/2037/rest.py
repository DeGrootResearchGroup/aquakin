exec(open("2037/h.py").read())
S=open("2037/loops.py").read(); exec(S[S.index("def nested"):S.index("for args in")])
import tempfile
def chain(n,passes=None):   # m0 -> m1 -> ... -> mn -> d; digested returned to mn, and each m(i) back to m(i-1)
    p=Plant("r",time_unit="d",**({"recycle_passes":passes,"recycle_tol":None} if passes else {}))
    for i in range(n+1): p.add_unit(MixerUnit(f"m{i}",["in","b"],D)); p.add_unit(SetpointSplitter(f"s{i}",D,output_port_flows={"b":40.},remainder_port="on")) if i else None
    p.add_unit(dig("d")); p.add_unit(SetpointSplitter("ds",D,output_port_flows={"b":50.},remainder_port="out")); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("raw",sl(),to="m0.in")
    for i in range(1,n+1): p.connect("m0" if i==1 else f"s{i-1}.on",f"m{i}.in"); p.connect(f"m{i}",f"s{i}"); p.connect(f"s{i}.b",f"m{i-1}.b")
    p.connect(f"s{n}.on","d"); p.connect("d","ds"); p.connect("ds.b",f"m{n}.b"); p.connect("ds.out","reject.in",translator=itf()); return p
for n in (1,3,5,6): tr(f"chain of {n} relays: RIGHT 288.15",lambda:[round(rej(chain(n,q))[0],5) for q in (None,1)])
# mixed reject whose T depends on flows: nested loop + a second digester on its own feed
def big(f=.3,rb=60.,compiled=False):
    p=Plant("g",time_unit="d")
    for u in (MixerUnit("w",["raw","b"],D),MixerUnit("x",["in","a"],D),SetpointSplitter("xs",D,output_port_flows={"b":rb},remainder_port="on"),dig("d"),RatioSplitter("ds",D,{"a":f,"j":.2,"out":.8-f}),dig("e",313.15),MixerUnit("j",["e","d"],D),MixerUnit("k",["j","out"],D),MixerUnit("reject",["in"],A)): p.add_unit(u)
    p.add_influent("raw",sl(T=F),to="w.raw"); p.add_influent("two",sl(Q=70.,T=295.,X_pr=3.),to="e")
    for a,b in (("w","x.in"),("x","xs"),("xs.on","d"),("xs.b","w.b"),("d","ds"),("ds.a","x.a"),("ds.j","j.d"),("e","j.e"),("j","k.j")): p.connect(a,b)
    p.connect("ds.out","reject.in",translator=itf()) if False else p.connect("ds.out","k.out"); p.connect("k","reject.in",translator=itf()); return p
RT=(100*F+70*295)/170; tr("big reject T: RIGHT",lambda:(RT,rej(big())))
def base_rej(p): o=p[("reject","out")]; return o
def G():
    # only part of digester d's sludge reaches the reject here, so T depends on the split
    p=big2(); p.check(); P=p.default_parameters(); y=p.initial_state(); o=[]; names=[n for n in P_names(p) if n.startswith("ds.") or n.startswith("xs.") or n.startswith("dsp.")]
    for n in names:
        i=p.parameter_index(n)
        for w in ("T","SALK"):
            f=lambda v:(lambda s:s.scalars["T"] if w=="T" else s.C[A.species_index["SALK"]])(p.outputs_at(0.,y,P.at[i].set(v))[("reject","out")]); v=float(P[i]); h=1e-5*max(v,1.); o.append((n,w,float(f"{float(jax.grad(f)(v)):.7g}"),float(f"{float((f(v+h)-f(v-h))/2/h):.7g}")))
    return o
def P_names(p):
    for a in ("parameter_names","list_parameters"): 
        if hasattr(p,a): r=getattr(p,a); return list(r() if callable(r) else r)
    return list(p.parameters_named(p.default_parameters()))
def big2():
    p=big(); q=Plant("g2",time_unit="d")
    for u in (MixerUnit("w",["raw","b"],D),MixerUnit("x",["in","a"],D),SetpointSplitter("xs",D,output_port_flows={"b":60.},remainder_port="on"),dig("d"),RatioSplitter("ds",D,{"a":.3,"j":.2,"waste":.5}),dig("e",313.15),MixerUnit("j",["e","d"],D),MixerUnit("reject",["in"],A)): q.add_unit(u)
    q.add_influent("raw",sl(T=F),to="w.raw"); q.add_influent("two",sl(Q=70.,T=295.,X_pr=3.),to="e")
    for a,b in (("w","x.in"),("x","xs"),("xs.on","d"),("xs.b","w.b"),("d","ds"),("ds.a","x.a"),("ds.j","j.d"),("e","j.e")): q.connect(a,b)
    q.connect("j","reject.in",translator=itf()); return q
def r2():
    qd=100/.7; j=.2*qd; return "RIGHT",(j*F+70*295)/(j+70),"GOT",rej(big2())[0]
tr("partial reject T",r2); tr("gradients (name, of, AD, FD)",G)
def gT():
    p=big2(); p.check(); y=p.initial_state(); P=p.default_parameters(); st=p._split_state(y); c=np.asarray(p.influents["raw"].C)[0]
    f=lambda T:p._resolve_streams(jnp.asarray(0.),st,P,design={"influent":{"raw":{"Q":jnp.asarray(100.),"C":jnp.asarray(c),"T":T}}})[0][("reject","out")]
    for w,g in (("T",lambda T:f(T).scalars["T"]),("SALK",lambda T:f(T).C[A.species_index["SALK"]])): print("   by feed T:",w,float(jax.grad(g)(F)),"FD",float((g(F+.01)-g(F-.01))/.02),"" if w=="SALK" else f"RIGHT {.2*100/.7/(.2*100/.7+70):.8f}")
tr("feed T",gT)
def spec():
    p=big2(); q=Plant.from_spec(yaml.safe_load(yaml.safe_dump(p.to_spec()))); c=p.compile(); y=p.initial_state(); a=rej(p); b=rej(q); k=c.outputs_at(0.,y)[("reject","out")]; return a,"reopened",b,"compiled",float(k.scalars["T"]),float(k.C[A.species_index["SALK"]])
tr("spec/compile",spec)
def ss():
    p=big2(); r=p.steady_state(); a=rej(p,y=r.state); s=p.solve((0,400.),t_eval=jnp.array([400.])); b=rej(p,y=s.state[-1]); return "steady",a,getattr(r,"converged",None),"400 d run",b,"compiled",rej(p,y=p.compile().steady_state().state)
tr("steady",ss); jax.clear_caches()
def heat():
    p=big2(); r=p.steady_state(); s=p.solve((0,1.),y0=r.state,t_eval=jnp.linspace(0,1,3)); e=p.evaluate(s); o=p.outputs_at(0.,r.state); d={}
    Qd,Td=float(o[("xs","on")].Q),float(o[("xs","on")].scalars["T"]); hand={"d":4.186*1000*Qd*(H-Td)/3600,"e":4.186*1000*70*(313.15-295)/3600}; return e.digester,{k:v for k,v in e.energy.items()},"hand kWh/d",hand,sum(hand.values()),[n for n in e.notes if "igest" in n or "heat" in n]
tr("heating",heat)
