from lib import *
M='''
model: {name: cl}
species:
  - {name: Cl, units: mg/L, default_concentration: 1.0}
  - {name: P, units: mg/L, default_concentration: 0.0}
parameters:
  k: {value: KK, units: 1/TU}
reactions:
  - {name: d, rate: "k*[Cl]", stoichiometry: {Cl: -1, P: 1}}
'''
for tu,s in (("d",86400),("s",1)):
    m,_=load(M.replace("KK",repr(0.1*s/86400)).replace("TU",tu))
    for tau in (2.,20.):
        ex=2/(1+0.1*tau/3)**3
        r=aquakin.TanksInSeries(m,m.default_conditions(),n_tanks=3,residence_time=tau*86400/s)
        x=r.steady_state({"Cl":2.0}); print(tu,tau,float(x.C_named("Cl")[0]),"exact",ex)
sys.stdout.flush()
# asm1 AS line on different clocks
a=aquakin.load_model("asm1")
feed={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
sec={"d":86400,"h":3600,"min":60,"s":1}
for tu in ("d","h","min","s"):
    f=sec[tu]/86400
    p=aquakin.Plant("p",time_unit=tu)
    p.add_unit(aquakin.CSTRUnit("t",a,volume=12000.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=100.*f)))
    p.add_influent("f",a.influent(feed,Q=1000.,T=293.15),to="t.in")
    r=p.steady_state(); n=a.species_index
    print(tu,"asm1 lagoon HRT 12 d", {k:round(float(r.state[n[k]]),3) for k in ("SS","SNH","SNO","XB_H","XB_A","SALK")},bool(r.converged),float(r.residual))
