from harness import *
warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant import SBRPhase, PlantSensitivitySettings as PS
m=aquakin.load_model("asm1")
h=1/24
ph=[SBRPhase("fill",1*h,feed=True),SBRPhase("react",4*h,kla=240.),SBRPhase("settle",0.75*h,settle=True),SBRPhase("decant",0.25*h,decant=True)]
pl=Plant("s",time_unit="d")
pl.add_unit(SBRUnit("sbr",m,ph,full_volume=1000.,feed_flow=400*24.,decant_flow=1600*24.,settling=InterfaceSettling(v_settle=2.0*24,area=200.,remix_rate=1000.),initial_fraction=0.55,conditions={"T":293.15},feed="storage",storage_volume=600.))
pl.add_influent("f",m.influent({"SS":70.,"XS":200.,"XB_H":30.,"SNH":30.,"SND":7.,"XND":10.,"SALK":7.},Q=1600.),to="sbr.feed")
P=6*h; te=jnp.asarray([P*k for k in range(1,9)])
s0=pl.solve((0.,40*P)).state[-1]
s=pl.solve((0.,8*P),t_eval=te,y0=s0)
n=["asm1.muA","sbr.decant_flow","sbr.react.kla"]
ts,ys,S,st=pl.solve_sensitivity(None,n,t_span=(0.,8*P),t_eval=te,y0=s0,return_stats=True)
i=m.species_index["SNH"]; nv=m.n_species
print("V",np.round(s.state[:,nv],3),np.round(ys[:,nv],3)); print("SNH",np.round(s.state[:,i],4),np.round(ys[:,i],4)); 
print(st)
p=pl.default_parameters()
for j,k in enumerate(n):
    ix=pl.parameter_index(k); d=1e-3*float(p[ix])
    a,b=[pl.solve((0.,8*P),t_eval=te,y0=s0,params=p.at[ix].add(z),rtol=1e-8).state for z in(d,-d)]
    fd=(a-b)/2/d
    print(k,"FD SNH",np.asarray(fd[-3:,i]),"S",np.asarray(S[-3:,i,j]))
