import sys,json,warnings,itertools,pathlib,numpy as np; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp
out={}
def rec(k,f):
    try:
        v=f(); out[k]=v if isinstance(v,(str,type(None),bool)) else np.asarray(v,float).round(12).tolist()
    except Exception as e: out[k]="ERR "+type(e).__name__+": "+str(e)[:140]
from aquakin.utils.unit_convert import conversion_factor
from aquakin.utils.units import parse_units,units_match
US="g/m3 mg/L g_COD/m3 gCOD/m3 kg_COD/m3 kgCOD/m^3 mol/L mol/m3 kmol/m3 M mM mmol/L umol/L uM ug/L µg/L ng/L g/L kg/m3 1/d d-1 d^-1 /d 1/h h-1 1/s s^-1 min-1 1/min m3/d L/s m3/h L/h m2/d cm2/s m2/s m/d m/h cm/h mm/s um kWh W/m3 g/(m3*d) g/(m3.d) g/m3/d g/m2/d mg/(L*h) g_O2/g_COD g_N/g_COD mol/mol - % ms mL/min mL ML/d kL/d MJ kJ/mol J/mol K degC g_TSS/m3 gSS/m3 mg_N/L mg-N/L eq/m3 mol_HCO3/m3 kmolC/m3 kmolN/kgCOD M-1.s-1 M^-1 s^-1 1/(M*s) L/(mol*s) L/mol/s m3/(g*d) m3/(g_TSS*d) mJ/cm2 J/m2 1/cm cm-1 L/(mg*m) mg*min/L mg·min/L g.m-3 g·m⁻³ m³/d kg/d kg/h t/d ppm ppb days hours year atm bar Pa 1000_m3/d dm3 dm3/s ha g/m^3 mol·L⁻¹ Mol/l mg/l g/l l/s m3/s m3 m2 m d h min s".split()
US=[u.replace("_m3/d"," m3/d") if u.startswith("1000") else u for u in US]
for u in US: rec("parse|"+u,lambda:str(parse_units(u)))
for a in US:
    for b in ("g/m3","mol/m3","mol/L","1/d","1/s","m3/d","m2/d","m3/(g*d)","L/(mol*s)","g/m2/d","J/m2","g/(m3*d)","m","m3"):
        rec(f"conv|{a}|{b}",lambda:conversion_factor(a,b))
from aquakin.core.time_expr import compile_time_expression
for e in ["1+2*t","sqrt(t-1)","log(t)","step(t-1)","step(1-t)","step(t)","clip(t,0.5,1.5)","max(t,1,2)","min(t,1)","mod(t,1)","floor(t)","sin(2*pi*t)","t**2","t**0.5","(t-1)**2","(t-1)**3","2**t","-t**2","2^t","t/t","exp(-t)","abs(t-1)","a*t","t%2","1e3","e","cos(t)","tan(t)","tanh(t)","if(t>1,1,2)","hour(t)","-2**2","2**-1","t*-1","--t","+t","1/0*t","safe_div(1,t)"]:
    for t in (0.,.5,1.,1.7,3.): rec(f"time|{e}|{t}",lambda:compile_time_expression(e,constants={"a":2.})(t))
    rec(f"timeg|{e}",lambda:jax.grad(lambda x:compile_time_expression(e,constants={"a":2.})(x))(1.7))
T="""model: {{name: z, description: d}}
species: [{{name: A, units: g/m3, default_concentration: 1}},{{name: B, units: g/m3, default_concentration: 1}}]
conditions: [{{name: T, units: K, default: 293.15}},{{name: pH, units: "-", default: 7}}]
parameters: {{k: {{value: 2.0, units: 1/d}}, n: {{value: 2.0}}, K: {{value: 0.5, units: g/m3}}}}
reactions: [{{name: r, rate: "{e}", stoichiometry: {{A: -1}}}},{{name: r2, rate: "{e} + 0*k", stoichiometry: {{B: 1}}}}]
"""
R=["k*[A]","k*[A]**n","k*[A]**0.5","k*[A]**-1","k*sqrt([A])","k*log([A])","k*monod([A],K)","k*monod_inh([A],K)","k*monod_ratio([A],[B],K)","k*monod_inh_ratio([A],[B],K)","k*safe_div([A],[B])","k*max([A],[B],1)","k*min([A],0.3)","k*exp(-[A])","arrhenius(k,5e4)*[A]","k*pH_switch(7.5)*[A]","k*pH_inhibit(5,7)*[A]","k*abs([A]-[B])","k*[A]/[B]","-k*[A]","k*-[A]","k*2**[A]","k*[A]**2**0.5","n**[A]*k","k*([A]-[B])**n","k*{T}/293.15*[A]","k*haldane([A],K,n)","k*step([A]-0.5)","k*tanh([A])","k*[A]^2"]
import tempfile,os
for e in R:
    f=tempfile.mktemp(suffix=".yaml",dir="tmp"); open(f,"w").write(T.format(e=e))
    try: m=aquakin.load_model_from_file(f)
    except Exception as x: out["rate|"+e]="ERR "+type(x).__name__+str(x).replace(f,"")[:200]; os.remove(f); continue
    os.remove(f); c={"T":jnp.array([293.15]),"pH":jnp.array([7.])}; p=m.default_parameters()
    for C in ((1.,1.),(0.,1.),(1.,0.),(0.,0.),(-.1,1.),(.25,2.),(-1e-9,-1e-9)):
        rec(f"rate|{e}|{C}",lambda:m.rates(jnp.array(C),p,c,0)); rec(f"jacC|{e}|{C}",lambda:jax.jacrev(lambda x:m.rates(x,p,c,0))(jnp.array(C))); rec(f"jacCf|{e}|{C}",lambda:jax.jacfwd(lambda x:m.rates(x,p,c,0))(jnp.array(C))); rec(f"jacp|{e}|{C}",lambda:jax.jacrev(lambda q:m.rates(jnp.array(C),q,c,0))(p))
json.dump(out,open(sys.argv[1],"w"))
