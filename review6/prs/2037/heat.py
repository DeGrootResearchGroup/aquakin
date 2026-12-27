exec(open("2037/h.py").read())
S=open("2037/loops.py").read(); exec(S[S.index("def nested"):S.index("for args in")])
import tempfile
def chain(n,passes=None):   # m0 -> m1 -> ... -> mn -> d; digested returned to mn, and each m(i) back to m(i-1)
    p=Plant("r",time_unit="d",**({"recycle_passes":passes,"recycle_tol":None} if passes else {}))
    for i in range(n+1): p.add_unit(MixerUnit(f"m{i}",["in","b"],D)); p.add_unit(SetpointSplitter(f"s{i}",D,output_port_flows={"b":40.},remainder_port="on")) if i else None
    p.add_unit(dig("d")); p.add_unit(SetpointSplitter("ds",D,output_port_flows={"b":50.},remainder_port="out")); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("raw",sl(),to="m0.in")
    for i in range(1,n+1): p.connect("m0" if i==1 else f"s{i-1}.on",f"m{i}.in"); p.connect(f"m{i}",f"s{i}"); p.connect(f"s{i}.b",f"m{i-1}.b")
    p.connect(f"s{n}.on","d"); p.connect("d","ds"); p.connect("ds.b",f"m{n}.b"); p.connect("ds.out","reject.in",translator=itf()); return p
# mixed reject whose T depends on flows: nested loop + a second digester on its own feed
def big(f=.3,rb=60.,compiled=False):
    p=Plant("g",time_unit="d")
    for u in (MixerUnit("w",["raw","b"],D),MixerUnit("x",["in","a"],D),SetpointSplitter("xs",D,output_port_flows={"b":rb},remainder_port="on"),dig("d"),RatioSplitter("ds",D,{"a":f,"j":.2,"out":.8-f}),dig("e",313.15),MixerUnit("j",["e","d"],D),MixerUnit("k",["j","out"],D),MixerUnit("reject",["in"],A)): p.add_unit(u)
    p.add_influent("raw",sl(T=F),to="w.raw"); p.add_influent("two",sl(Q=70.,T=295.,X_pr=3.),to="e")
    for a,b in (("w","x.in"),("x","xs"),("xs.on","d"),("xs.b","w.b"),("d","ds"),("ds.a","x.a"),("ds.j","j.d"),("e","j.e"),("j","k.j")): p.connect(a,b)
    p.connect("ds.out","reject.in",translator=itf()) if False else p.connect("ds.out","k.out"); p.connect("k","reject.in",translator=itf()); return p
def big2():
    p=big(); q=Plant("g2",time_unit="d")
    for u in (MixerUnit("w",["raw","b"],D),MixerUnit("x",["in","a"],D),SetpointSplitter("xs",D,output_port_flows={"b":60.},remainder_port="on"),dig("d"),RatioSplitter("ds",D,{"a":.3,"j":.2,"waste":.5}),dig("e",313.15),MixerUnit("ef",["in"],D),MixerUnit("j",["e","d"],D),MixerUnit("reject",["in"],A)): q.add_unit(u)
    q.add_influent("raw",sl(T=F),to="w.raw"); q.add_influent("two",sl(Q=70.,T=295.,X_pr=3.),to="ef.in")
    for a,b in (("w","x.in"),("x","xs"),("xs.on","d"),("xs.b","w.b"),("d","ds"),("ds.a","x.a"),("ds.j","j.d"),("ef","e"),("e","j.e")): q.connect(a,b)
    q.connect("j","reject.in",translator=itf()); return q
def heat():
    p=big2(); r=p.steady_state(); s=p.solve((0,1.),y0=r.state,t_eval=jnp.linspace(0,1,3)); e=p.evaluate(s); o=p.outputs_at(0.,r.state); d={}
    Qd,Td=float(o[("xs","on")].Q),float(o[("xs","on")].scalars["T"]); hand={"d":4.186*1000*Qd*(H-Td)/3600,"e":4.186*1000*70*(313.15-295)/3600}; return e.digester,{k:v for k,v in e.energy.items()},"hand kWh/d",hand,sum(hand.values()),[n for n in e.notes if "igest" in n or "heat" in n]
tr("heating",heat)
