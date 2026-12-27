"""A user's stateless unit that guards its input (equinox error_if) or looks a value up in outside code (pure_callback) between two ASM1 tank pairs: >=50 states, default settings.
RIGHT: the solve runs, as it does with IntegratorConfig(colored_jacobian=False); no value handed to the unit is ever NaN or negative."""
from plants import *
import equinox as eqx
from aquakin.plant.units import StatelessUnit
A=aquakin.load_model('asm1'); print(aquakin.__file__); seen=[]
class Thru(StatelessUnit):
    input_ports=property(lambda s:['in']); output_ports=property(lambda s:['out'])
    def __init__(s,f): s.name='u'; s.model=A; s.f=f
    def compute_outputs(s,t,state,inputs,params,signals=None): i=inputs['in']; return {'out':i.with_C(s.f(i.C))}
    def flow_outputs(s,q,params,ctx=None): return {'out':q['in']}
def guard_nan(c): return eqx.error_if(c,jnp.any(jnp.isnan(c)),'nan reached the unit')*.9
def guard_neg(c): return eqx.error_if(c,jnp.any(c<-1e3),'strongly negative')*.9
def host(c):
    c=np.asarray(c); seen.append(c.copy())
    if not np.isfinite(c).all(): raise ValueError('table lookup got '+str(c[...,:3]))
    return c*.9
@jax.custom_jvp
def look(c): return jax.pure_callback(host,jax.ShapeDtypeStruct(c.shape,c.dtype),c,vmap_method='broadcast_all')
@look.defjvp
def _(p,d): return look(p[0]),.9*d[0]
def plant(f):
    p=Plant('w',time_unit='d')
    for n in 'abcd': p.add_unit(tank(n,A,aer=Aeration(kla=100.)))
    p.add_unit(Thru(f)); p.connect('a','b'); p.connect('b','u'); p.connect('u','c'); p.connect('c','d'); p.add_influent('feed',A.influent(F,Q=1000.),to='a.in'); return p
for n,f in dict(guard_nan=guard_nan,guard_neg=guard_neg,callback=look).items():
    for lab,ic in dict(default=IntegratorConfig(),dense=IntegratorConfig(colored_jacobian=False)).items():
        seen.clear()
        try: r=f"{float(plant(f).solve((0.,.2),t_eval=jnp.array([0.,.2]),integrator=ic).state[-1].sum()):.8f}"
        except Exception as e: r=type(e).__name__+' '+[l for l in str(e).splitlines() if l.strip()][-1][:200]
        print(TREE,n,lab,r,'| values handed over that are not finite:',sum(not np.isfinite(x).all() for x in seen),flush=True)
