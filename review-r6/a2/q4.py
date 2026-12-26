from lib import *
from q1 import full
sec={"d":86400,"h":3600,"min":60,"s":1}
ref=None
extra='''
gases:
  pH_field: pH
  species:
    S_O: {gas: O2, molar_mass: 32000}
    S_IC: {gas: CO2, molar_mass: 12000, volatile_fraction: carbonate}
'''
res={}
def T(label,f):
    try: 
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always"); v=f()
        w=[str(x.message)[:200] for x in ws]
        print(label,v,w if w else ""); sys.stdout.flush()
        return v
    except Exception as e: print(label,"ERR",repr(e)[:300]); sys.stdout.flush()
from aquakin.core.ph_solver import equilibrium_constants
for tu in ("d","h","s"):
    f=sec[tu]/86400
    m,_=load(full(tu=tu,f=f,extra=extra))
    b=aquakin.BatchReactor(m,m.default_conditions())
    T(tu+" batch .1 d",lambda: np.asarray(b.solve(m.default_concentrations(),t_span=(0,.1/f)).C[-1]).round(6))
    T(tu+" batch time_unit=d",lambda: np.asarray(b.solve(m.default_concentrations(),t_span=(0,.1),time_unit="d").C[-1]).round(6))
    for ptu in {tu,"d"}:
        fp=sec[ptu]/86400
        p=aquakin.Plant("p",time_unit=ptu)
        p.add_unit(aquakin.CSTRUnit("t",m,volume=1000.,input_port_names=["in"],conditions={"T":288.15},aeration=aquakin.Aeration(kla=100.*fp,species="S_O",do_sat=9.,stripped="model",air={"CO2":0.01})))
        p.add_unit(aquakin.HeadspaceDigesterUnit("h",m,volume=500.,gas_volume=50.)) if False else None
        p.add_influent("f",m.influent({"S_S":300.,"S_NH":30.,"S_IC":60.,"S_Ca":80.,"X_cal":.1,"X_H":5.},Q=2000.*f,T=288.15),to="t.in")
        def run():
            s=p.solve(t_span=(0,.5/fp)); return np.asarray(s.state[-1]).round(5)
        T(f"{tu} model {ptu} plant",run)
        if tu=="d":
            y=p.initial_state(); d=np.asarray(p.derivative(y,p.default_parameters(),t=0.))
            C=m.default_concentrations(); inf={"S_S":300.,"S_NH":30.,"S_IC":60.,"S_Ca":80.,"X_cal":.1,"X_H":5.}
            Cin=np.array([inf.get(s,0.) for s in m.species]); base=np.asarray(dc(m))+2*(Cin-np.asarray(C))
            pH=float(m.derived_condition_fn(C,m.default_parameters(),m.default_conditions().fields,0)["pH"])
            K=equilibrium_constants(288.15); h=10**-pH; fr=h*h/(h*h+float(K["co3_1"])*h+float(K["co3_1"]*K["co3_2"]))
            H=3.4e-4*math.exp(2300*(1/288.15-1/298.15)); sat=H*.01*101325*12000/1000
            r=100*math.sqrt(1.91/2.42)*(sat-fr*60)
            print("hand strip CO2",r,"plant",d[5]-base[5],"O2",d[1]-base[1],100*(9-6),"others",np.abs((d-base)[[0,2,3,4,6,7]]).max(),"pH",pH)
    # digester headspace
    for ptu in {tu,"d"}:
        fp=sec[ptu]/86400
        p=aquakin.Plant("p",time_unit=ptu)
        p.add_unit(aquakin.plant.HeadspaceDigesterUnit("h",m,volume=500.,gas_volume=50.,conditions={"T":308.15}))
        p.add_influent("f",m.influent({"S_S":300.,"S_NH":30.,"S_IC":600.,"S_Ca":80.,"X_cal":.1,"X_H":5.,"S_O":8.},Q=200.*f,T=288.15),to="h.in" if False else "h.inlet")
        def run():
            s=p.solve(t_span=(0,5/fp)); g=p.units["h"].biogas(s.state[-1]) if False else None; return np.asarray(s.state[-1]).round(5)
        T(f"{tu} model {ptu} plant HEADSPACE",run)
