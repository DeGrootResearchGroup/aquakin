import json,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np, aquakin, jax.numpy as jnp
import types; sys.modules['qsdsan']=types.ModuleType('q')
from cases import *
src=open('qs_dyn.py').read().split("\nB1=")[1].split("\nif __name__")[0]; exec("B1="+src)
w=sys.argv[1]; kind,mod=w.split('_',1); a1=mod.startswith('asm1')
m=aquakin.load_model('asm1' if a1 else 'asm2d'); p=np.array(m.default_parameters())
for k,(q,v) in (P1 if a1 else P2).items(): p[m.param_index[k]]=v*(1e-3 if k in ALK2 else 1)
def vec(d):
    C=np.zeros(m.n_species)
    for k,v in d.items(): C[m.species_index[k]]=v*(1e-3 if k=='SALK' and not a1 else 1)
    return jnp.asarray(C)
st=np.asarray(m.compute_stoich(jnp.asarray(p))).copy()
B,F=(B1,F1) if a1 else (B2,F2); SP=SP1 if a1 else SP2; DO='SO' if a1 else 'SO2'
q=json.load(open(f'qd_{w}.json')); Q=np.array(q['Y'])
if kind=='batch':
    r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-10,atol=1e-11))
    A=np.asarray(r.solve(vec(B),params=jnp.asarray(p),t_span=(0.,1.),t_eval=jnp.asarray(q['t'])).C)
else:
    from scipy.optimize import fsolve
    from aquakin.plant.plant import Plant; from aquakin.plant.cstr import CSTRUnit,Aeration
    pl=Plant('one',time_unit='d'); pl.add_unit(CSTRUnit(name='tank',model=m,volume=1000.,input_port_names=['inlet'],conditions={'T':293.15},aeration=Aeration(kla=120.,do_sat=8.,species=DO)))
    pl.add_influent('feed',m.influent({k:v*(1e-3 if k=='SALK' and not a1 else 1) for k,v in F.items()},Q=200.),to='tank.inlet')
    pp=pl.parameter_values(); pre=('asm1.' if a1 else 'asm2d.')
    for i,n in enumerate(m.parameters): pp=pp.at[pl.parameter_index(pre+n)].set(p[i])
    y0=vec({**B,DO:2.}); ss=pl.solve(t_span=(0.,400.),t_eval=jnp.asarray([400.]),params=pp,y0=y0,rtol=1e-9,atol=1e-9)
    A=np.asarray(ss.state)[:, :m.n_species]
worst=[]
for k,qk in SP.items():
    a=A[:,m.species_index[k]]*(1e3 if k=='SALK' and not a1 else 1); b=Q[:,q['ids'].index(qk)]/(12 if k=='SALK' else 1)
    d=np.abs(a-b); s=np.abs(b).max() if kind=='batch' else abs(b[-1])
    worst.append((d.max()/max(s,1e-6),k,a[-1],b[-1]))
worst.sort(reverse=True); print(w); [print('  %.2e %-6s aq %.8g qs %.8g'%x) for x in worst[:7]]
