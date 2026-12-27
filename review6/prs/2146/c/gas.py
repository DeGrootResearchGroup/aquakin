"""Digester gas, heat and COD against my own figures, on a day and an hour clock: ADM1 fed from a storage tank that fills, beside a headspace digester."""
import sys,warnings; warnings.simplefilter("ignore"); sys.path.append("/tmp/claude-0/s/258095737608/scratchpad/pr/2146b")
import aquakin,jax.numpy as jnp,numpy as np; from aquakin import *; from aquakin.plant import *; from aquakin.plant.digester import ADM1DigesterUnit; from aquakin.plant.performance import evaluate_plant,EvaluationSettings
from tests.validation.bsm2_digester_reference import INFLUENT,Q_FEED,REFERENCE_SS
new="2146b" in aquakin.__file__; print(aquakin.__file__.split("/")[-3]); ad=aquakin.load_model("adm1"); core=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/2146b/examples/plantwide/models/plantwide_core.yaml"); i=ad.species_index
C0=np.asarray(ad.default_concentrations()).copy(); [C0.__setitem__(i[k],v) for k,v in REFERENCE_SS.items()]
def build(c,head=True,two=True):
    k={"d":1.,"h":24.}[c]; p=Plant("p",time_unit=c)
    p.add_unit(StorageTank("st",ad,volume=600.,output_flow=.6*Q_FEED/k,initial_fraction=.5,initial_concentrations=ad.concentrations(INFLUENT))); p.add_unit(MixerUnit("mx",["o","b"],ad)); p.add_unit(ADM1DigesterUnit("A",ad,3400.,conditions={"T":308.15}))
    p.add_influent("fA",InfluentSeries.constant(ad,Q=Q_FEED,**INFLUENT),to="st.in"); p.connect("st.out","mx.o"); p.connect("st.bypass","mx.b"); p.connect("mx","A"); ov={"A":C0}
    if two: p.add_unit(ADM1DigesterUnit("B",ad,1700.,conditions={"T":318.15})); p.add_unit(MixerUnit("mB",["in"],ad)); p.add_influent("fB",InfluentSeries.constant(ad,Q=.5*Q_FEED,**INFLUENT),to="mB.in"); p.connect("mB","B"); ov["B"]=C0
    if head: p.add_unit(HeadspaceDigesterUnit("H",core,2000.,200.,conditions={"T":311.15,"pH":7.1})); p.add_unit(MixerUnit("mH",["in"],core)); p.add_influent("fH",InfluentSeries.constant(core,Q=100.,SF=300.,SNH4=40.,XS=22000.),to="mH.in"); p.connect("mH","H")
    return p,k,p.initial_state(overrides=ov)
def own_adm1(p,s,n,T):
    "BSM2's formulae: kg CH4/d. R_T, vapour pressure and k_P of ADM1 at the digester's temperature"
    v=np.asarray(p._params_for_unit(n,p.default_parameters())); g=lambda q:float(v[ad.parameters.index(q)]); T0=g("T_ref_gas"); RT=g("R_T")*T/T0; pw=g("p_h2o")*np.exp(5290*(1/T0-1/T)); X=np.asarray(s.unit_state(n)); h,c,o=(X[:,i["S_gas_"+q]] for q in("h2","ch4","co2")); pc=RT*c/64; P=RT*h/16+pc+RT*o+pw; Q=g("k_P")*np.maximum(P-g("P_atm"),0)*P/g("P_atm"); return pc/P*g("P_atm")*16/RT*Q
for c in ("d","h"):
    p,k,y0=build(c); t=np.linspace(0,6.,121); s=p.solve((0,6.*k),y0=y0,t_eval=jnp.asarray(t*k),rtol=1e-7); av=lambda f:np.trapezoid(f,t)/6.
    V=np.asarray(s.unit_state("st"))[:,-1]; Qa=np.asarray(s.stream("mx.out").Q)*k; print(c,"storage level",np.round(V[[0,20,40,60,120]],3),"feed of A per day at",np.round(Qa[[0,20,60,120]],3),"water error of the tank %.1e"%(Q_FEED*6-np.trapezoid(Qa,t)-(V[-1]-V[0])))
    G={}
    for n,T in (("A",308.15),("B",318.15)):
        mine=av(own_adm1(p,s,n,T)); got=float(p.digester_gas(s,**({"digester":n} if new else {})).methane_production()); G[n]=(got,mine)
    got=p.digester_gas(s,**({"digester":"H"} if new else {})).methane_production()
    # methane of H by its own COD balance: in - out - held
    gh=p.units["H"]; print("  methane kg/d, got and mine:",{n:(round(x,4),round(y,4)) for n,(x,y) in G.items()},"H",round(float(got),4))
    mb=p.mass_balance(s); tot=sum(x for x,_ in G.values())+float(got); print("  biogas_COD got",mb.gas_detail.get("biogas_COD"),"mine (4 g/g, 6 d)",tot*4000*6,"COD imbalance / inflow %.1e"%(float(mb["COD"].imbalance)/float(mb["COD"].inflow)))
    ev=evaluate_plant(p,s); w=1.163*1e0; hq=1.1628; heat=hq*(av(Qa)*20+.5*Q_FEED*30+100*23); print("  evaluate: methane",ev.digester.get("methane"),"mine",tot,"| heating",ev.digester.get("heating"),"mine (4.186 kJ/kg/K, 1000 kg/m3)",heat,[n for n in ev.notes if "energy" in n or "digest" in n],flush=True)
