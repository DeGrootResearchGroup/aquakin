from lib import *
from dataclasses import dataclass
from aquakin import ASTNode
def P(l,f):
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always"); v=f()
        w=[str(x.message)[:260] for x in ws]
        print(f"[{l}]",v,("| WARN "+" || ".join(w)) if w else "")
    except Exception as e: print(f"[{l}] {type(e).__name__}: {str(e)[:330]}")
    sys.stdout.flush()
B='''
model: {{name: {n}}}
species:
  - {{name: A, units: g/m3, default_concentration: 4.0}}
  - {{name: B, units: g/m3, default_concentration: 1.0}}
{sp}
conditions:
{cond}
parameters:
  k: {{value: 2.0, units: 1/d}}
  K: {{value: 3.0, units: g/m3}}
  n: {{value: 2.0, units: "-"}}
{par}
reactions:
  - {{name: r, rate: "{rate}", stoichiometry: {{A: -1, B: 1}}}}
{rx}
'''
def b(rate="k*[A]",n="m",cond="  - {name: T, units: K, default: 293.15}",par="",rx="",sp=""): return B.format(n=n,cond=cond,par=par,rate=rate,rx=rx,sp=sp)
def mk(name,kind,f,extra=()):
    @dataclass(frozen=True)
    class N(aquakin.RateFunction):
        X: ASTNode
        K: ASTNode
        KIND=kind; FUNCTION_NAME=name; EXTRA_CONDITIONS=extra
        op=staticmethod(f)
    return N
R=aquakin.register_rate_function
R(mk("ff","ff",lambda o:o[0]/(o[1]+o[0])))
t=b("k*ff([A],K)*[A]"); path=w("ff.yaml",t)
m1=aquakin.load_model_from_file(path); print("v1",dc(m1), 2*4/7*4)
R(mk("ff","ff",lambda o:o[1]/(o[1]+o[0])))
print("old model after re-register",dc(m1))
m2=aquakin.load_model_from_file(path); print("v2 same file",dc(m2),2*3/7*4)
import copy
m1b=__import__("dataclasses").replace(m1); print("replace(m1)",dc(m1b))
import pickle
P("pickle",lambda: dc(pickle.loads(pickle.dumps(m1))))
# via path same & reactor cache: solves of old and new
r1=aquakin.BatchReactor(m1,m1.default_conditions()); r2=aquakin.BatchReactor(m2,m2.default_conditions())
C=m1.default_concentrations()
P("solves old,new",lambda:(np.asarray(r1.solve(C,t_span=(0,.2)).C[-1]),np.asarray(r2.solve(C,t_span=(0,.2)).C[-1])))
# many reactions using it with mixed operand types / constants / nested, scalar vs kernel
rx="\n".join(f'  - {{name: q{i}, rate: "{e}", stoichiometry: {{B: 1}}}}' for i,e in enumerate(["ff(3.0,[B])","ff(ff([A],K),n)*k","ff([A]+[B],K*2)","k*ff({T},K)","ff(k,n)+ff(n,k)","ff([A],K)*ff([B],K)","-ff([A],K)","1-ff(K,[A])**2"]))
m3,_=load(b(rx=rx))
def cmp():
    a=np.asarray(m3.rates(m3.default_concentrations(),m3.default_parameters(),m3.default_conditions().fields,0)); k=m3._rate_kernel; m3._rate_kernel=None
    s=np.asarray(m3.rates(m3.default_concentrations(),m3.default_parameters(),m3.default_conditions().fields,0)); m3._rate_kernel=k; return k is not None,a,abs(a-s).max()
P("vec vs scalar",cmp)
g=lambda o:o[1]/(o[1]+o[0]); print([g((3,1)),2*g((g((4,3)),2)),g((5,6)),2*g((293.15,3)),g((2,2))*2,g((4,3))*g((1,3)),-g((4,3)),1-g((3,4))**2])
# functions that reduce / control flow
R(mk("fg","fg",lambda o: jnp.max(jnp.asarray(o))))     # reduces across batch!
m4,_=load(b(rate="fg([A],K)",rx='  - {name: q, rate: "fg([B],n)", stoichiometry: {B: 1}}'))
def cmp4(m):
    a=np.asarray(m.rates(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)); k=m._rate_kernel; m._rate_kernel=None
    s=np.asarray(m.rates(m.default_concentrations(),m.default_parameters(),m.default_conditions().fields,0)); m._rate_kernel=k; return a,s
P("reducing op jnp.max(jnp.asarray(o)): kernel, scalar (right: 4, 2)",lambda:cmp4(m4))
R(mk("fh","fh",lambda o: jnp.max(jnp.stack(o))))
P("jnp.max(jnp.stack(o))",lambda:cmp4(load(b(rate="fh([A],K)",rx='  - {name: q, rate: "fh([B],n)", stoichiometry: {B: 1}}'))[0]))
R(mk("fc","fc",lambda o: o[0]*(o[2]/293.15),extra=("T",)))
P("extra cond",lambda:cmp4(load(b(rate="fc([A],K)",rx='  - {name: q, rate: "fc([B],n)", stoichiometry: {B: 1}}'))[0]))
P("extra cond undeclared",lambda:cmp4(load(b(rate="fc([A],K)",cond="  []"))[0]))
P("extra cond degC model",lambda:cmp4(load(b(rate="fc([A],K)",cond="  - {name: T, units: degC, default: 20.0}"))[0]))
# loader cache of load_model for shipped extends
# param with the function's name
P("param named ff",lambda: dc(load(b(rate="k*ff([A],K)*ff",par="  ff: {value: 3.0, units: '-'}"))[0]))
P("register named exp",lambda:R(mk("exp","zz",g)))
P("register name w/ space",lambda:R(mk("a b","zz",g)))
P("register python kw",lambda:R(mk("x-y","zz2",g)))
P("latex/units/jacobian pattern",lambda:(m2.to_latex(),m2.check_units()))
from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
P("pattern",lambda:(structural_sparsity_pattern(m2)))
# conditions
P("cond same name as species/param",lambda: dc(load(b(rate="k*{k}*[A]*{A}",cond="  - {name: k, units: '-', default: 5.0}\n  - {name: A, units: '-', default: 7.0}"))[0]))
P("temp degC arrhenius",lambda: dc(load(b(rate="arrhenius(k,50000)*[A]",cond="  - {name: T, units: degC, default: 20.0}"))[0])); print(2*4*math.exp(-50000/8.314462618/293.15))
P("temp °C",lambda: dc(load(b(rate="arrhenius(k,50000)*[A]",cond="  - {name: T, units: °C, default: 20.0}"))[0]))
P("temp F",lambda: dc(load(b(rate="arrhenius(k,50000)*[A]",cond="  - {name: T, units: degF, default: 68.0}"))[0]))
P("temp C",lambda: dc(load(b(rate="arrhenius(k,50000)*[A]",cond="  - {name: T, units: C, default: 20.0}"))[0]))
P("Temp named, arrhenius",lambda: dc(load(b(rate="arrhenius(k,50000)*[A]",cond="  - {name: Temp, units: degC, default: 20.0}"))[0]))
md,_=load(b(rate="k*[A]*{T}",par="  kt: {value: 1.0, units: 1/d, temperature: {theta: 1.07, ref_T: 20.0}}",cond="  - {name: T, units: degC, default: 20.0}",rx='  - {name: q, rate: "kt*[B]", stoichiometry: {B: -1}}'))
P("degC reactor given K",lambda: aquakin.BatchReactor(md,md.default_conditions().with_(T=293.15)).solve(C,t_span=(0,.1)).C[-1])
P("degC dc",lambda: (dc(md,T=30.0), -2*4*30, 240-1.07**10))
def pl(T):
    p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",md,volume=100.,input_port_names=["in"],conditions={"T":T})); p.add_influent("f",md.influent({"A":4.},Q=100.,T=303.15),to="t.in"); 
    y=p.initial_state(); return np.asarray(p.derivative(y,p.default_parameters(),t=0.))
P("plant degC model, unit T=20",lambda: pl(20.0)); print("expect at 30C:", 4-4-240, 240-1.07**10-1)
P("plant degC model, unit T=293.15",lambda: pl(293.15))
