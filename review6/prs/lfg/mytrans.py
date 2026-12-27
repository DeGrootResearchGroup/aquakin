"""User-written translators (ASM1 -> ASM1 kg-ish copy and ASM1 -> ASM2d), >=50 states, default settings.
RIGHT: pattern covers every nonzero of a sampled dense Jacobian; the default solve equals the dense-Jacobian solve."""
from plants import *
import equinox as eqx
from aquakin.plant.translators import translator_coupling_pattern
A=aquakin.load_model('asm1'); B=aquakin.load_model('asm2d'); print(aquakin.__file__)
ia={s:i for i,s in enumerate(A.species)}; ib={s:i for i,s in enumerate(B.species)}
class T:
    def __init__(s,f,ph=False): s.source_model=A; s.target_model=B; s.f=f; s.needs_dest_pH=ph
    def translate(s,C_source,digester_pH=None): return s.f(C_source,digester_pH)
def base(c):
    o=jnp.zeros(B.n_species)
    for x,y in [('SO','SO2'),('SO','SO'),('SNH','SNH4'),('SNH','SNH'),('SNO','SNO3'),('SNO','SNO'),('SI','SI'),('XI','XI'),('XS','XS'),('XB_H','XH'),('XB_A','XAUT'),('SS','SF'),('SALK','SALK')]:
        if x in ia and y in ib: o=o.at[ib[y]].set(c[ia[x]])
    return o
XS,XI,SF,XH=ib['XS'],ib['XI'],ib['SF'],ib['XH']
def host(c): return np.asarray(c)*.5
@jax.custom_jvp
def look(c): return jax.pure_callback(host,jax.ShapeDtypeStruct(c.shape,c.dtype),c,vmap_method='broadcast_all')
@look.defjvp
def _(p,d): return look(p[0]),.5*d[0]
def switch(c,pH):  # only above 5000 g/m3 of XI does XI spill to XS
    o=base(c); e=jnp.maximum(c[ia['XI']]-5000.,0.); return o.at[XS].add(e).at[XI].add(-e)
def loop(c,pH):
    o=base(c); z=jax.lax.while_loop(lambda s:s[1]<3,lambda s:(.5*s[0]+.1*c[ia['XB_H']],s[1]+1),(c[ia['SS']],0))[0]; return o.at[SF].set(z)
def solve(c,pH):
    M=jnp.array([[2.,1.],[1.,3.]])+jnp.eye(2)*1e-3*c[ia['SI']]; z=jnp.linalg.solve(M,jnp.array([c[ia['XS']],c[ia['XB_H']]])); return base(c).at[jnp.array([XS,XH])].set(z)
def table(c,pH): return base(c).at[SF].add(look(c[ia['XND']]))
def interp(c,pH): return base(c).at[SF].add(jnp.interp(c[ia['XP']],jnp.array([0.,100.,200.]),jnp.array([0.,0.,50.])))
def cond(c,pH): return jax.lax.cond(c[ia['XS']]>4000.,lambda c:base(c).at[SF].add(c[ia['XP']]),base,c)
def guard(c,pH): return eqx.error_if(base(c),c[0]<-1e3,'bad')
def ph_none(c,pH): return base(c)*(1. if pH is None else .9+0*pH)
def ph_float(c,pH): return base(c).at[SF].add(c[ia['XP']]*10**(-float(7. if pH is None else pH))*1e6)
def ph_if(c,pH):
    o=base(c)
    return o.at[SF].add(c[ia['XP']]) if pH is not None and pH>7.5 else o
def plant(t):
    p=Plant('w',time_unit='d')
    for n in 'ab': p.add_unit(tank(n,A,aer=Aeration(kla=100.)))
    for n in 'cd': p.add_unit(tank(n,B))
    p.connect('a','b'); p.connect('b','c',translator=t); p.connect('c','d'); p.add_influent('feed',A.influent(F,Q=1000.),to='a.in'); return p
rng=np.random.default_rng(3)
import os
for f in [x for x in (ph_float,ph_if,switch,loop,solve,table,interp,cond,guard,ph_none) if not os.environ.get("ONLY") or x.__name__ in os.environ["ONLY"].split(",")]:
    t=T(f); out=[]
    try:
        P=np.asarray(translator_coupling_pattern(t)); J=np.zeros_like(P)
        g=jax.jit(jax.vmap(jax.jacfwd(lambda c:t.translate(c,None))))
        c=jnp.asarray(np.maximum(np.abs(np.asarray(A.default_concentrations())),1e-3)*10.**rng.uniform(-2,3,(400,A.n_species)))
        J=(np.asarray(g(c))!=0).any(0); out.append(f'pattern {P.sum()} true {J.sum()} missed {(J&~P).sum()}')
    except Exception as e: out.append('PATTERN '+type(e).__name__+' '+str(e).splitlines()[0][:110])
    for lab,ic in dict(default=IntegratorConfig(),dense=IntegratorConfig(colored_jacobian=False)).items():
        try: out.append(f"{lab} {float(plant(t).solve((0.,2.),t_eval=jnp.array([0.,2.]),integrator=ic).state[-1].sum()):.6f}")
        except Exception as e: out.append(lab+' '+type(e).__name__+' '+str(e).splitlines()[0][:110])
    print(TREE,f.__name__,' | '.join(out),flush=True)
