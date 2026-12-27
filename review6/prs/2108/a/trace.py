"""A tank whose biomass X starts to take up a micropollutant M on day 5 (a term the unit's declared pattern lacks). The user asks for d(M)/d(everything).
The size of M in the model's unit is varied (1e-9 kg/m3 = 1 ug/m3 = 1 ng... per litre). RIGHT: dense gradient and central differences. A wrong gradient must come with the warning's repair."""
import warnings,sys,numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin import *; from aquakin.plant import *; from aquakin.plant.influent import InfluentSeries
from aquakin.utils.run_warnings import collect_warnings
from aquakin.plant import colored; TREE=aquakin.__file__.split('/')[-3]
m=aquakin.load_model_from_file('trace.yaml'); ix=m.species_index; START=5.
class Late(CSTRUnit):
    def rhs(self,t,state,inputs,params,signals=None):
        d=super().rhs(t,state,inputs,params,signals); return d.at[ix['M']].add(-.2*jnp.clip(t-START,0.,1.)*state[ix['X']]*state[ix['M']])
def plant(sc):
    p=Plant('w',time_unit='d'); p.add_unit(Late('a',m,volume=100.,input_port_names=['in'],conditions={'T':293.15},initial_concentrations=jnp.array([2.,sc,.1])) if 'initial_concentrations' in CSTRUnit.__dataclass_fields__ else Late('a',m,volume=100.,input_port_names=['in'],conditions={'T':293.15}))
    p.add_influent('f',InfluentSeries.constant(m,{'X':1.,'M':sc,'S':.3},Q=20.),to='a.in'); return p
def grad(sc,ic,**k):
    p=plant(sc); q=p.default_parameters(); y=p.initial_state().at[ix['M']].set(sc); f=lambda z:p.solve((0.,8.),jnp.array([8.]),params=z,y0=y,rtol=1e-8,atol=jnp.array([1e-9,1e-9*sc,1e-9]),integrator=ic,**k).state[-1,ix['M']]/sc
    with collect_warnings() as w: g=np.asarray(jax.grad(f)(q)); jax.effects_barrier()
    return p,f,q,g,[e['message'][:200] for e in w if 'sparsity pattern' in e['message']]
if __name__=='__main__':
    for sc in(1.,1e-4,1e-6,1e-8,1e-9,1e-10,1e-12):
        p,f,q,c,w=grad(sc,IntegratorConfig(colored_jacobian=True)); _,_,_,d,_=grad(sc,IntegratorConfig(colored_jacobian=False)); i=p.parameter_index('trace.kx'); h=1e-4; F=(float(f(q.at[i].add(h)))-float(f(q.at[i].add(-h))))/2/h
        print(f"{TREE} M ~ {sc:g} kg/m3: d(M/M0)/d(kx) coloured {c[i]:.6g} dense {d[i]:.6g} differences {F:.6g} | largest error of any derivative {np.max(abs(c-d))/np.max(abs(d)):.1e} | warnings {len(w)} {w[0][-250:-60] if w else ''}{'   <<<< SILENT' if abs(c[i]-d[i])>1e-6*abs(d[i]) and not w else ''}",flush=True)
