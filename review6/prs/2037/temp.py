exec(open("2037/h.py").read()); from aquakin.plant import engine as EN; from aquakin.plant.temperature import *
SRC=open("2037/mix.py").read(); exec(SRC[SRC.index("def setl"):SRC.index("def liq")])
def alone(C,T,Q=100.):   # a stream of liquid C at T through the interface behind a mixer
    p=Plant("x",time_unit="d"); p.add_unit(MixerUnit("j",["c"],D)); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("x",InfluentSeries.constant(D,Q=Q,T=T,**{s:float(v) for s,v in zip(D.species,C) if "gas" not in s}),to="j.c"); p.connect("j","reject.in",translator=itf()); return rej(p)[1]
C0=D.default_concentrations(); it=itf()
old=getattr(EN,"_stream_pH",None)
def atTop(self,model,C,scalars,P): return old(self,model,C,{**scalars,"T":jnp.asarray(308.15)},P)
for nm,C in (("default digested liquid",C0),("same, S_IN .13 S_IC .15 (BSM2-like)",C0.at[D.species_index["S_IN"]].set(.0945).at[D.species_index["S_IC"]].set(.1526).at[D.species_index["S_cat"]].set(0.).at[D.species_index["S_an"]].set(.0052))):
    def f():
        o=[]
        for T in (308.15,298.15,288.15,280.): 
            EN._stream_pH=old; a=alone(C,T); r=None
            if old: EN._stream_pH=atTop; r=round(alone(C,T),3); EN._stream_pH=old
            o.append((T,round(a,3),r))
        return "(T, GOT, with pH taken at the interface's 35 C)",o
    tr(nm,f)
def cooled(T,C):
    p=Plant("s",time_unit="d"); p.temperature_model=HeatBalanceTemperature(); st=StorageTank("st",D,160.,output_flow=100.); p.add_unit(dig("d")); p.add_unit(st); p.add_unit(MixerUnit("j",["o","b"],D)); p.add_unit(MixerUnit("reject",["in"],A)); p.add_influent("f",sl(Q=100.),to="d"); p.connect("d","st"); p.connect("st.out","j.o"); p.connect("st.bypass","j.b"); p.connect("j","reject.in",translator=itf()); p.check(); return p
def hb():
    p=cooled(0,0); y=p.initial_state(); lab=p.state_names() if hasattr(p,"state_names") else None; T=HeatBalanceTemperature().tracked_units(p); return T,y[-len(T):],rej(p)
tr("heat balance storage",hb)
def hbc(Tk):
    p=cooled(0,0); y=p.initial_state(); T=p.temperature_model.tracked_units(p); y=y.at[y.size-len(T)+T.index("st")].set(Tk); return rej(p,y=y)
for Tk in (308.15,288.15): tr(f"heat balance storage tank at {Tk} (T RIGHT 288.15)",lambda:hbc(Tk))
def raw(f):
    p=Plant("b",time_unit="d"); p.add_unit(dig("d")); p.add_unit(MixerUnit("j",["d","r"],D)); p.add_unit(MixerUnit("reject",["in"],A)); r={"X_ch":10.,"X_pr":10.,"X_li":10.,"S_IC":.008,"S_IN":.002,"S_cat":.006}
    p.add_influent("f",sl(Q=100.),to="d"); p.add_influent("r",D.influent(r,Q=f*100.,T=285.),to="j.r"); p.connect("d","j.d"); p.connect("j","reject.in",translator=itf()); g=rej(p); EN._stream_pH=atTop; h=rej(p)[1]; EN._stream_pH=old
    R=alone(jnp.asarray(D.concentrations(r,base="zero")),308.15); d=97.7629633583829; return "alk GOT",round(g[1],3),"pH at 35 C",round(h,3),"RIGHT mean of parts",round((d+f*R)/(1+f),3)
if old:
    for f in (.2,1.,3.): tr(f"digested + {f} raw sludge at 285 K",lambda:raw(f))
