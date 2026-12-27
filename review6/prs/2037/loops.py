exec(open("2037/h.py").read())
def nested(ra,rb,raw=100.,tol="d",passes=None,order=0,T=F,seed=False,frac=False):
    """raw -> w -> x -> xs(plit): b back to w, on -> d -> ds: a back to x, out -> reject"""
    kw={}; 
    if passes: kw["recycle_passes"]=passes
    if tol!="d": kw["recycle_tol"]=tol
    p=Plant("n",time_unit="d",**kw); U=[MixerUnit("w",["raw","b"],D),MixerUnit("x",["in","a"],D),SetpointSplitter("xs",D,output_port_flows={"b":rb},remainder_port="on"),dig("d"),SetpointSplitter("ds",D,output_port_flows={"a":ra},remainder_port="out"),MixerUnit("reject",["in"],A)]
    for u in (U if order==0 else U[::-1]): p.add_unit(u)
    p.add_influent("raw",sl(Q=raw,T=T),to="w.raw")
    for a,b in (("w","x.in"),("x","xs"),("xs.on","d"),("d","ds"),("xs.b","w.b"),("ds.a","x.a")): p.connect(a,b)
    p.connect("ds.out","reject.in",translator=itf()); return p
for args in ((0,0),(50,0),(0,60),(50,60),(900,300),(5000,50)):
    tr(f"nested a={args[0]} b={args[1]}: reject T (RIGHT 288.15)",lambda:rej(nested(*args)))
for k in (dict(passes=1,tol=None),dict(passes=2,tol=None),dict(passes=3,tol=None),dict(passes=12,tol=None),dict(order=1)): tr(f"nested 50,60 {k}",lambda:rej(nested(50,60,**k)))
tr("nested raw 0",lambda:rej(nested(50,60,raw=0.)))
# two digesters each with a return crossing: d1 effluent returned to d0's mixer, d0's to d1's
def cross(q01,q10,T0=285.,T1=295.):
    p=Plant("c",time_unit="d")
    for i in (0,1): p.add_unit(MixerUnit(f"m{i}",["raw","x"],D)); 
    for i in (0,1): p.add_unit(dig(f"d{i}",H+8*i)); p.add_unit(SetpointSplitter(f"s{i}",D,output_port_flows={"x":(q01,q10)[i]},remainder_port="out")); p.add_influent(f"r{i}",sl(Q=100.*(1+i),T=(T0,T1)[i]),to=f"m{i}.raw")
    p.add_unit(MixerUnit("j",["a","b"],D)); p.add_unit(MixerUnit("reject",["in"],A))
    for i in (0,1): p.connect(f"m{i}",f"d{i}"); p.connect(f"d{i}",f"s{i}"); p.connect(f"s{i}.x",f"m{1-i}.x"); p.connect(f"s{i}.out","j."+"ab"[i])
    p.connect("j","reject.in",translator=itf()); return p
tr("cross returns 40/70: RIGHT",lambda:((100*285+200*295)/300,rej(cross(40.,70.))[0]))
# loop through the water line (digester reject + thickener) and digester-side loop at once
def frac(f,T=F,p2=False):
    p=Plant("f",time_unit="d"); p.add_unit(MixerUnit("w",["raw","b"],D)); p.add_unit(dig("d")); p.add_unit(RatioSplitter("s",D,{"b":f,"out":1-f})); p.add_unit(MixerUnit("j",["d","cold"],D)); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("raw",sl(T=T),to="w.raw"); p.add_influent("cold",sl(Q=50.,T=280.),to="j.cold")
    p.connect("w","d"); p.connect("d","s"); p.connect("s.b","w.b"); p.connect("s.out","j.d"); p.connect("j","reject.in",translator=itf()); return p
for f in (0.,.3,.98,.999): tr(f"ratio return {f}: RIGHT {(100*F+50*280)/150:.6f}",lambda:rej(frac(f))[0])
tr("ratio return 1.0 (nothing out): RIGHT 280",lambda:rej(frac(1.))[0])
def series():
    p=frac(.4); tt=np.linspace(0,1,49); p.influents["raw"]=InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(100+50*np.sin(6.283*tt)),C=jnp.tile(D.concentrations({"X_ch":5.},base="zero"),(49,1)),T=jnp.asarray(285+5*tt),model=D)
    s=p.solve((0,1.),t_eval=jnp.array([0.,.25,1.])); return [(float(x),float((q*(285+5*x)+50*280)/(q+50))) for x,q in zip(s.t,(100,100+50*np.sin(6.283*.25),100+50*np.sin(6.283)))],[float(x) for x in p.stream(s,"reject").T]
tr("varying feed T: RIGHT, GOT",series)
def noT(): 
    p=frac(.4); p.influents["raw"]=InfluentSeries.constant(D,Q=100.,X_ch=5.) ; return rej(p)
tr("raw without T",noT)
def allno():
    p=Plant("z",time_unit="d"); p.add_unit(MixerUnit("w",["raw","b"],D)); p.add_unit(dig("d")); p.add_unit(RatioSplitter("s",D,{"b":.3,"out":.7})); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("raw",InfluentSeries.constant(D,Q=100.,X_ch=5.),to="w.raw"); p.connect("w","d"); p.connect("d","s"); p.connect("s.b","w.b"); p.connect("s.out","reject.in",translator=itf()); return out(p,("reject","out")).scalars
tr("no feed has T",allno)
def g():
    p=frac(.4); p.check(); P=p.default_parameters(); n=[k for k in p.parameters_named(P) if k.startswith("s.")] if hasattr(p,"parameters_named") else ["s.b"]; i=p.parameter_index(n[0]); f=lambda v:out(p,("reject","out"),params=P.at[i].set(v)).scalars["T"]; h=1e-4; return n,float(jax.grad(f)(.4)),float((f(.4+h)-f(.4-h))/2/h)
tr("grad reject T by return fraction (RIGHT 40*..: Q out=100 const -> 0)",g)
