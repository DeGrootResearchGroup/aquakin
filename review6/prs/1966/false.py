exec(open("1966/pre.py").read()); k=dict(use_takacs=False); te=jnp.array([0.,.02]); so=lambda p,**a:p.solve((0.,.02),te,**a)
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS as S19
p=b1(plain,288.15,**k); q=p.default_parameters(); I=lambda n:p.parameter_index("asm1."+n)
W("params=model.default_parameters()",lambda:so(p,params=plain.default_parameters()),0); W("  steady",lambda:p.steady_state(params=plain.default_parameters()),0)
all_=q
for n in S19: all_=all_.at[I(n)].multiply(1.01)
W("all replaced",lambda:so(p,params=all_),0)
W("muA replaced: rest named",lambda:so(p,params=q.at[I("muA")].set(.6)),1); r,w,_=rec(lambda:so(p,params=q.at[I("muA")].set(.6))); print("    full:",w[0].message)
rt=q
for n in ("muH","muA","bH","bA","ka","kh"): rt=rt.at[I(n)].multiply(1.01)
W("only the temperature-corrected ones replaced",lambda:so(p,params=rt),0)
W("no T",lambda:so(b1(plain,None,**k)),0); W("set bsm at 10 C",lambda:so(b1(bs(),283.15,**k)),0); W("bsm2 model 10 C",lambda:so(b1(bsm2_asm1_model(),283.15,**k)),0)
W("feed at exactly 293.15 (benchmark rates, 1.7333)",lambda:so(b1(plain,293.15,**k)),0)
def degC():
    p=build_bsm1(plain,**k); p.add_influent("feed",plain.influent(FEED,Q=18446.,T=20.,units={"T":"degC"})); return so(p)
W("feed at 20 degC",degC,0)
def ser(a,m=293.15):
    t=np.linspace(0,1,49); s=plain.influent(FEED,Q=18446.); C=np.tile(np.asarray(s.C)[:1],(49,1)); p=build_bsm1(plain,**k); p.add_influent("feed",InfluentSeries(t=jnp.asarray(t),Q=jnp.full(49,18446.),C=jnp.asarray(C),model=plain,T=jnp.asarray(m+a*np.sin(2*np.pi*t)))); return p
W("T series 20 +- 3",lambda:so(ser(3.)),1); W("T series constant 20",lambda:so(ser(0.)),0)
b2=build_bsm2(); b2.add_influent("feed",bsm2_constant_influent(b2.units["tank1"].model)); W("BSM2",lambda:so(b2),0)
ap=Plant("own",time_unit="d"); ap.add_unit(CSTRUnit("t",plain,1000.,["in"],aeration=Aeration(kla=100.),conditions={"T":288.15})); ap.add_influent("f",plain.influent(FEED,Q=1000.,T=288.15),to="t.in"); W("own plant on asm1 at 15",lambda:so(ap),0)
d=pathlib.Path(tempfile.mkdtemp()); ap.to_spec(d/"f.yaml"); import yaml; y=yaml.safe_load(open(d/"f.yaml")); nm=next(iter(y["models"])); y["models"][nm]["parameters"]=dict(S19); yaml.safe_dump(y,open(d/"g.yaml","w")); W("own plant whose file lists the 19 values, 15 C",lambda:so(Plant.from_spec(d/"g.yaml")),1)
y["models"][nm]["parameters"]["muH"]=5.; yaml.safe_dump(y,open(d/"h.yaml","w")); W("  one changed",lambda:so(Plant.from_spec(d/"h.yaml")),1)
def heat(T,m=plain):
    p=b1(m,T,**k); p.set_temperature_model(HeatBalanceTemperature()); return p
W("heat balance, T=15 feed",lambda:so(heat(288.15)),1); W("heat balance, set bsm",lambda:so(heat(288.15,bs())),0)
def heatno(): p=heat(None); return so(p)
W("heat balance, no feed T",heatno,0)
import aquakin.plant as AP
a2=aquakin.load_model("asm2d"); A=build_a2o(a2); A.add_influent("feed",a2o_influent(a2)) if "a2o_influent" in dir(AP) else None
W("A2O",lambda:so(A),0)
