import aquakin,numpy as np,jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.metrics import derived_TSS
A=aquakin.load_model('asm1');F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.02,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("waste",.01,waste=True),SBRPhase("idle",.05)]
for Vs in (400.,60.):
    sb=SBRUnit("sbr",A,ph,full_volume=1000.,feed_flow=5500.,decant_flow=5000.,waste_flow=5000.,settling=InterfaceSettling(v_settle=Vs,area=200.),particulate_species=["XI","XS","XB_H","XB_A","XP","XND"],initial_fraction=.45,conditions={"T":293.15},feed="storage",storage_volume=900.)
    p=Plant('s',time_unit='d');p.add_unit(sb);p.add_influent('feed',InfluentSeries.constant(A,Q=5500*.1/.58,**F),to='sbr.feed')
    T=.58*40;t=np.linspace(T-.58*2,T,2001);s=p.solve(t_span=(0.,T),t_eval=jnp.asarray(t))
    for e in('effluent','waste'):
        x=p.stream(s,'sbr.'+e);q=np.asarray(x.Q);tss=np.asarray([float(derived_TSS(c,A)) for c in np.asarray(x.C)]) if 0 else np.asarray(x.C)[:,[A.species_index[k] for k in("XI","XS","XB_H","XB_A","XP")]].sum(1)*.75
        print(Vs,e,'flow-weighted TSS',round(np.trapezoid(q*tss,t)/np.trapezoid(q,t),1))
