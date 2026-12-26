from q7 import P
from lib import *
from aquakin.core.ph_solver import equilibrium_constants
print("=======q9")
G='''
model: {{name: g}}
species:
  - {{name: SO, units: g_O2/m3, default_concentration: 2.0, composition: {{COD: -1.0}}}}
  - {{name: SIC, units: g_C/m3, default_concentration: 60.0, composition: {{C: 1.0}}}}
  - {{name: SCH4, units: g_COD/m3, default_concentration: 20.0, composition: {{COD: 1.0, C: 0.1875}}, dissolved_gas: true}}
  - {{name: SS, units: g_COD/m3, default_concentration: 50.0, composition: {{COD: 1.0, C: 0.3125}}}}
conditions:
  - {{name: {Tn}, units: {u}, default: {T}}}
  - {{name: pH, units: "-", default: 7.0}}
parameters:
  k: {{value: 1.0, units: 1/d}}
clip_negative_states: true
gases:
  temperature_field: {Tn}
  temperature_units: {tu}
  pH_field: pH
  species:
    SO: {{gas: O2, molar_mass: 32000}}
    SIC: {{gas: CO2, molar_mass: 12000, volatile_fraction: carbonate}}
    SCH4: {{gas: CH4, molar_mass: 64000}}
reactions:
  - {{name: r, rate: "k*[SS]", stoichiometry: {{SS: -1, SCH4: 1, SIC: 0.125}}}}
'''
mk=load(G.format(Tn="T",u="K",T=293.15,tu="kelvin"))[0]; mc=load(G.format(Tn="T",u="degC",T=20.0,tu="celsius"))[0]
mt=load(G.format(Tn="Temp",u="K",T=293.15,tu="kelvin"))[0]
def pl(m,U,cond,Tin=303.15,heat=False,**kw):
    p=aquakin.Plant("p",time_unit="d")
    if U=="cstr": u=aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["inlet"],conditions=cond,aeration=aquakin.Aeration(kla=50.,do_sat=9.,stripped="model",**kw))
    else: u=aquakin.plant.HeadspaceDigesterUnit("t",m,volume=100.,gas_volume=20.,conditions=cond)
    p.add_unit(u); p.add_influent("f",m.influent({"SS":4000. if U!="cstr" else 300.,"SIC":80.},Q=50.,T=Tin),to="t.inlet"); return p
der=lambda p: np.asarray(p.derivative(p.initial_state(),p.default_parameters(),t=0.))
def hand(T,kla=50.,theta=1.,cond_T=None):
    K=equilibrium_constants(T); h=1e-7; k1,k2=float(K["co3_1"]),float(K["co3_2"]); fr=h*h/(h*h+k1*h+k1*k2)
    H=lambda a,b: a*math.exp(b*(1/T-1/298.15))
    c=50*theta*math.sqrt(1.91/2.42)*(H(3.4e-4,2300)*4.2e-4*101325*12-fr*60)
    m=50*theta*math.sqrt(1.84/2.42)*(H(1.4e-5,1600)*1.9e-6*101325*64-20)
    return [0.5*80-.5*60+.125*50+c, -.5*20+50+m]
print("hand 303.15",hand(303.15)); print("hand 293.15",hand(293.15))
P("K",lambda: der(pl(mk,"cstr",{"T":293.15,"pH":7.}))[1:3]); P("C",lambda: der(pl(mc,"cstr",{"T":20.,"pH":7.}))[1:3])
P("Temp-named",lambda: der(pl(mt,"cstr",{"Temp":293.15,"pH":7.}))[1:3])
P("Temp-named set_temperature(10)",lambda: pl(mt,"cstr",{"Temp":293.15,"pH":7.}).set_temperature(10.).units["t"].conditions)
P("Temp-named check",lambda: str(pl(mt,"cstr",{"Temp":293.15,"pH":7.}).check())[:500])
P("theta corr",lambda: der(pl(mk,"cstr",{"T":293.15,"pH":7.},temperature_correction=True))[1:3]); print(hand(303.15,theta=1.024**10))
def bal(U,m,cond):
    p=pl(m,U,cond); s=p.solve(t_span=(0,20.),t_eval=jnp.linspace(0,20,2001)); b=p.mass_balance(s,components=("COD","C")); return str(b)
P("bal cstr",lambda: bal("cstr",mk,{"T":293.15,"pH":7.})); P("bal hs",lambda: bal("h",mk,{"T":308.15,"pH":7.})); 
P("hs C vs K",lambda: (der(pl(mc,"h",{"T":35.,"pH":7.}))-der(pl(mk,"h",{"T":308.15,"pH":7.}))))
def unit(n):
    c={"T":293.15,"pH":7.}; a=aquakin.Aeration(kla=50.,do_sat=9.,stripped="model")
    p=aquakin.Plant("p",time_unit="d")
    if n=="mbr": u=aquakin.plant.MBRUnit("t",mk,volume=100.,input_port_names=["inlet"],conditions=c,aeration=a,permeate_flow=25.) 
    p.add_unit(u); p.add_influent("f",mk.influent({"SS":300.,"SIC":80.},Q=50.,T=303.15),to="t.inlet"); return der(p)[1:3]
P("mbr",lambda: unit("mbr"))
