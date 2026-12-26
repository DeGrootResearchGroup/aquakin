import sys,warnings,pathlib,numpy as np,jax.numpy as jnp,inspect
warnings.simplefilter("always")
import aquakin,aquakin.plant as ap
from aquakin.plant.sbr import SBRPhase,SBRUnit
from aquakin.plant.settling import InterfaceSettling,LayeredSettling
from aquakin.utils.yaml_text import dump_yaml,load_yaml
m=aquakin.load_model("asm1"); C=np.array(m.default_concentrations())
XS=("XI","XS","XB_H","XB_A","XP","XND")
def build(mod,feed="continuous"):
    p=ap.Plant("p",time_unit="d")
    F=ap.InfluentSeries.constant(m,dict(zip(m.species,map(float,C))),Q=300.)
    # 6 h cycle: feed 1 h at 1800, react 3 h, settle 1 h, decant 1 h at 1800 (75 m3 of 475)
    ph=[SBRPhase("fill",1/24,feed=True),SBRPhase("react",3/24,kla=200.,mixed=True),SBRPhase("settle",1/24,settle=True),SBRPhase("decant",1/24,decant=True)]
    p.add_unit(SBRUnit("sbr",m,ph,1000.,1800.,1800.,mod,particulate_species=XS,initial_fraction=.6,feed="continuous" if False else "storage",storage_volume=300.,conditions={"T":293.15}))
    p.add_influent("feed",F,to="sbr.feed"); return p
kg=lambda p,sol,t:None
def decanted(p,y,t0):
    ts=jnp.linspace(t0,t0+1/24,41)
    sol=p.solve((t0,t0+1/24),y0=y,t_eval=ts)
    s=p.stream(sol,"sbr.effluent"); i=[m.species_index[x] for x in XS[:5]]
    X=np.asarray(s.C)[:,i].sum(1)*np.asarray(s.Q); return np.trapezoid(X[:-1],np.asarray(ts)[:-1])/1000, np.asarray(s.C)[1,i].sum()
mode=sys.argv[1]
for nm,mod in (("interface",InterfaceSettling(v_settle=100.,area=100.)),("layered",LayeredSettling())if False else ("interface2",InterfaceSettling(v_settle=30.,area=100.))):
    p=build(mod); t_end=5/24+3*.25  # end of a settle
    if mode=="save":
        sol=p.solve((0,t_end),t_eval=jnp.array([0.,t_end])); y=sol.state[-1]
        pathlib.Path(nm+"_state.yaml").write_text(dump_yaml({u:{k:float(v) for k,v in e.items()} for u,e in p.named_state(y).items()}))
    else: y=p.state_from_named(load_yaml(pathlib.Path(nm+"_state.yaml").read_text()))
    n=p.named_state(y)["sbr"]; print(nm,{k:round(float(v),4) for k,v in n.items() if k in("V","clarity","supernatant.ratio")})
    print("  solids decanted from the file, kg COD:",decanted(p,y,t_end))
    if mode!="save":
        e=dict(load_yaml(pathlib.Path(nm+"_state.yaml").read_text())); e["sbr"]["supernatant.ratio"]=1-e["sbr"]["clarity"]
        print("  with ratio = 1 - clarity:",decanted(p,p.state_from_named(e),t_end))
        sol=p.solve((0,t_end),t_eval=jnp.array([0.,t_end])); print("  the run made here end to end:",decanted(p,sol.state[-1],t_end))
