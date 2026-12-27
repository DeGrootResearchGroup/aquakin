exec(open("2037/h.py").read()); from aquakin.plant.temperature import *
def setl(p,liq):
    p.check(); y=p.initial_state(); s=p.states_by_unit(y); return jnp.concatenate([s[n] if n not in liq else s[n].at[:liq[n].size].set(liq[n]) for n in p._unit_order]) 
def liq(m=D,**k): return m.concentrations(k,base="defaults") if True else None
# hand interface alkalinity: conserved strong charge. alk(liquid) with interface ON the digester
def single(L,T=H,Q=100.,Tf=F,m=D,a=A):
    p=Plant("1",time_unit="d"); p.add_unit(dig("d",T,m)); p.add_unit(MixerUnit("reject",["in"],a)); p.add_influent("f",sl(m,Q=Q,T=Tf),to="d.feed" if "feed" in p.units["d"].input_ports else "d"); p.connect("d","reject.in",translator=itf(m,a)); return rej(p,y=setl(p,{"d":L}))
L0=liq(S_cat=.06); L1=liq(S_ac=1.5)
def two(T0=H,T1=H,Q0=100.,Q1=300.,F0=285.,F1=295.,L=(L0,L1),extra=None,clock="d",m=D,a=A,tm=None):
    k=24. if clock=="h" else 1.; p=Plant("2",time_unit=clock,**({"temperature_model":tm} if tm else {}))
    p.add_unit(dig("d0",T0,m)); p.add_unit(dig("d1",T1,m)); p.add_unit(MixerUnit("j",["a","b"]+(["c"] if extra else []),m)); p.add_unit(MixerUnit("reject",["in"],a)); p.add_influent("f0",sl(m,Q=Q0,T=F0),to="d0"); p.add_influent("f1",sl(m,Q=Q1,T=F1),to="d1"); p.connect("d0","j.a"); p.connect("d1","j.b")
    if extra: p.add_influent("x",extra,to="j.c")
    p.connect("j","reject.in",translator=itf(m,a)); return p,setl(p,{"d0":L[0],"d1":L[1]})
for T0,T1 in ((H,H),(H,328.15),(318.15,300.)):
    def f():
        p,y=two(T0,T1); g=rej(p,y=y); s=[single(L,T)[1] for L,T in ((L0,T0),(L1,T1))]; return f"alk {g[1]:.4f} RIGHT mean {(s[0]+3*s[1])/4:.4f} (each {s[0]:.2f} {s[1]:.2f})  T {g[0]:.5f} RIGHT 292.5"
    tr(f"two digesters {T0} {T1}",f)
def strong(C,m=D): # conserved: alkalinity by strong ions, mol/m3 (interface: S_cat-S_an... = charge the interface's SALK must equal at the liquid's own electroneutral pH, less NH4 made organic)
    return None
for Tx in (280.,F,H):
    def f():
        x=InfluentSeries.constant(D,Q=400.,T=Tx,**{s:float(v) for s,v in zip(D.species,liq(S_cat=.05)) if "gas" not in s}); p,y=two(extra=x); g=rej(p,y=y)
        q=Plant("x",time_unit="d"); q.add_unit(MixerUnit("j",["c"],D)); q.add_unit(MixerUnit("reject",["in"],A)); q.add_influent("x",x,to="j.c"); q.connect("j","reject.in",translator=itf()); sx=rej(q); s=[single(L)[1] for L in (L0,L1)]; return f"alk {g[1]:.4f} RIGHT mean of parts {(s[0]*100+300*s[1]+400*sx[1])/800:.4f} (other sludge alone {sx[1]:.4f})  T {g[0]:.4f} RIGHT {(100*285+300*295+400*Tx)/800:.4f}"
    tr(f"plus other sludge at {Tx}",f)
def water():
    p,y=two(extra=InfluentSeries.constant(D,Q=400.,T=280.)); g=rej(p,y=y); s=[single(L)[1] for L in (L0,L1)]; return g[1],"RIGHT",(s[0]*100+300*s[1])/800,"T",g[0],(28500+88500+400*280)/800
tr("plus pure water 280 K",water)
tr("same liquid, one digester, by its T: alkalinity must not depend",lambda:[(T,round(single(L0,T)[1],3)) for T in (293.15,H,328.15)])
def hr(): p,y=two(Q0=100./24,Q1=300./24,clock="h"); return rej(p,y=y),rej(*[z for z in ()]) if 0 else ""
tr("hourly clock",hr); tr("daily",lambda:rej(two()[0],y=two()[1]))
import tempfile
exec(open("2103/n/h.py").read().split("def cp(")[1].join(["def cp(",""]).split("def drop")[0]) if 0 else None
def kgu():
    U={**D.species_units}; f=[]; cod=[s for s in D.species if "COD" in D.species_units[s].upper()]; m=dataclasses.replace(D,name="adm1_g",species_units={**U,**{s:"gCOD/m3" for s in cod}}); return m
def chain(units,tm=None,Q=100.,start=None,Tdig=H):
    p=Plant("c",time_unit="d",**({"temperature_model":tm} if tm else {})); p.add_unit(dig("d",Tdig)); last="d.effluent"; p.add_influent("f",sl(Q=Q),to="d")
    for u in units: p.add_unit(u); p.connect(last,f"{u.name}.{u.input_ports[0]}"); last=f"{u.name}.{u.output_ports[0]}"
    p.add_unit(MixerUnit("reject",["in"],A)); p.connect(last,"reject.in",translator=itf()); return p
tr("series d then d2 (own pH of d2)",lambda:rej(chain([dig("d2",328.15)])))
for n,u in (("thickener under",lambda:IdealThickener("t",D,target_tss_percent=3.)),("clarifier",lambda:IdealClarifier("c",D,underflow_Q=20.)),("dose",lambda:DosingUnit("dose",Reagent.from_species(D,S_cat=1.),flow=1.)),("cstr adm1",lambda:CSTRUnit("post",D,200.,["in"],conditions={"T":308.15}))):
    tr(n,lambda:(rej(chain([u()])),"no unit",rej(chain([]))))
def storage(full,Qin=100.,Qout=160.,tm=None):
    st=StorageTank("st",D,160.,output_flow=Qout,initial_fraction=full); p=Plant("s",time_unit="d",**({"temperature_model":tm} if tm else {})); p.add_unit(dig("d")); p.add_unit(st); p.add_unit(MixerUnit("j",["o","b"],D)); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("f",sl(Q=Qin),to="d"); p.connect("d","st"); p.connect("st.out","j.o"); p.connect("st.bypass","j.b"); p.connect("j","reject.in",translator=itf()); return p
for full in (.5,.95): 
    for tm in (None,HeatBalanceTemperature()): 
        def f(): p=storage(full,Qout=60.,tm=tm); p.check(); return rej(p),"tank liquid T",{k:round(float(v.scalars.get("T",0)),2) for k,v in p.outputs_at(0.,p.initial_state()).items() if k[0] in("d","st","j")},{k:round(float(v.scalars.get("T_feed",0)),2) for k,v in p.outputs_at(0.,p.initial_state()).items() if k[0] in("d","st","j")}
        tr(f"storage {full} {type(tm).__name__}",f)
def empty():
    p=storage(.5,Qin=0.,Qout=60.); return rej(p)
tr("storage fed 0, releasing",empty)
