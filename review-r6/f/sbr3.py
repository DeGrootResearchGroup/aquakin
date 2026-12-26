exec(open("sbr2.py").read().split('mode=sys.argv[1]')[0])
# state as saved at the end of whole cycles (t=1 d), and as an initial_state file of a study
import sys
mod=InterfaceSettling(v_settle=100.,area=100.); p=build(mod)
if sys.argv[1]=="save":
    sol=p.solve((0,1.),t_eval=jnp.array([0.,1.])); pathlib.Path("eoc.yaml").write_text(dump_yaml({u:{k:float(v) for k,v in e.items()} for u,e in p.named_state(sol.state[-1]).items()}))
y=p.state_from_named(load_yaml(pathlib.Path("eoc.yaml").read_text())); n=p.named_state(y)["sbr"]; print({k:round(float(v),4) for k,v in n.items() if k in("V","clarity","supernatant.ratio")},"first cycle decant",decanted(p,p.solve((0,5/24),y0=y,t_eval=jnp.array([0.,5/24])).state[-1],5/24))
