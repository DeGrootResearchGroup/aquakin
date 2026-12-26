import warnings,tempfile,os,sys,numpy as np,jax,jax.numpy as jnp; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__)
from aquakin import *; from aquakin.plant import Plant,CSTRUnit,InfluentSeries
def show(l,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=f"{type(e).__name__}: {str(e)[:230]}"
    print(f"{l}: {v}  W:{[str(x.message)[:230] for x in w if 'x64' not in str(x.message)]}",flush=True)
def L(y): p=os.path.join(tempfile.mkdtemp(),"m.yaml"); print(y,file=(h:=open(p,"w")));h.close(); return load_model_from_file(p)
from cases import Y,K
base=Y([("k*[A]",K("1/d"))])
show("shared parameter",lambda:L(Y([("k*[A]",{})]).replace("species:\n","parameters:\n  k: {value: 2.0, units: 1/d}\nspecies:\n",1)).time_unit)
show("shared parameter, light",lambda:L(Y([("mu*{I}/(KI+{I})*[A]",{})],{"I":("umol/m2/s",1.)}).replace("species:\n","parameters:\n  mu: {value: 2.0, units: 1/d}\n  KI: {value: 2.0, units: umol/m2/s}\nspecies:\n",1)).time_unit)
show("named expression",lambda:L(Y([("g*[A]",K("1/d"))]).replace("reactions:\n","expressions:\n  g: 'k2*2.0'\nreactions:\n",1).replace("species:\n","parameters:\n  k2: {value: 2.0, units: 1/d}\nspecies:\n",1)).time_unit)
exec(open("hill.py").read())
show("custom fn hill",lambda:L(Y([("k*hill([A],Kh,n)*[A]",{**K("1/d"),"Kh":(1.,"g/m3"),"n":(1.,"-")})])).time_unit)
show("custom fn hill, Kh unread",lambda:L(Y([("k*hill([A],Kh,n)*[A]",{**K("1/d"),"Kh":(1.,"mg/L as O2 eq"),"n":(1.,"none")})])).time_unit)
show("temperature block, theta 'none'",lambda:L(base.replace("units: '1/d'}","units: '1/d', temperature: {theta: th, ref_T: 293.15}}").replace("species:\n","parameters:\n  th: {value: 1.07, units: dimensionless}\nspecies:\n",1)).time_unit)
show("edited units",lambda:(lambda m:(m.time_unit,m.parameter_units.update({"r0.k":"1/h"}),m.time_unit))(L(base)))
for u in("K","degC","C","°C","celsius","kelvin","deg C","degF","F","","Kelvin","oC","degree_C","°K","degK"):
    def g():
        m=L(base.replace("units: 'K'",f"units: '{u}'")); return m.time_unit
    show(f"model T {u!r}",g)
m=L(base)
for u,T in(("K",293.15),("degC",20.),("degF",68.),("deg C",20.),("°C",20.),("Celsius",20.),("celsius",20.),("kelvin",293.15),("",293.15),("degF",293.15),("K",20.)):
    def g():
        s=InfluentSeries.constant(m,{"A":1.},Q=100.,T=T,units={"T":u}); return float(np.asarray(s.T).ravel()[0])
    show(f"influent T {T} in {u!r}",g)
for a,b in(("atm","Pa"),("atm","bar"),("mol/L/atm","mol/m3/Pa"),("mg/dl","mg/L"),("g/hl","g/m3"),("dL","L"),("hL","m3"),("katm","Pa"),("Atm","Pa")): show(f"factor {a}->{b}",lambda:conversion_factor(a,b))
def tr():
    def f(s):
        M=load_model("wats_sewer"); return M.default_concentrations().sum()*s*(1. if M.time_unit=="d" else 2.)
    return float(jax.jit(f)(1.)),load_model("wats_sewer").time_unit
show("jit time_unit",tr)
def pl(name,unit):
    M=load_model(name); d={"d":1.,"h":24.,"s":86400.}[unit]; P=Plant("p",time_unit=unit)
    P.add_unit(CSTRUnit("t",model=M,volume=100.,input_port_names=["i"],conditions={k:float(v[0]) for k,v in M.default_conditions().fields.items()}))
    C=M.default_concentrations(); per=d if False else 1.
    q=100. if M.time_unit=="d" else 100./86400.
    P.add_influent("f",InfluentSeries.constant(M,{n:float(C[i]) for n,i in M.species_index.items()},Q=q),to="t.i"); T=.02
    s=np.asarray(P.solve((0.,T*d),jnp.asarray([T*d]),y0=C*0.7,atol=1e-13).state[-1]); return s
for n in("asm1","asm2d_tud","wats_sewer","ozone_bromate","uv_h2o2","precipitation_struvite_calcite","adm1"):
    r={}
    for u in("d","h","s"):
        try: r[u]=pl(n,u)
        except Exception as e: r[u]=str(type(e).__name__)
    print(n,[f"{np.linalg.norm(v):.12g}" if not isinstance(v,str) else v for v in r.values()],"max rel between clocks",f"{max(np.max(np.abs(r['h']-r['d'])/(np.abs(r['d'])+1e-9*np.abs(r['d']).max())),np.max(np.abs(r['s']-r['d'])/(np.abs(r['d'])+1e-9*np.abs(r['d']).max()))):.1e}" if not any(isinstance(v,str) for v in r.values()) else "",flush=True)
