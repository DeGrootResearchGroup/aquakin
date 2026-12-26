"""python bsm2_7d.py <out.pkl> <as_is|no_decay_C|both_old|pka_old> [days]: BSM2, DO control as in the docs: constant-influent steady state and a dry-weather run.
On the checkout, 'both_old' gives adm1 its 0.6.0 decay stoichiometry (no C_bac-C_xc to S_IC, #1465) and pKa_IN 8.955 (#1881)."""
import sys,os,pickle,time,warnings; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.plant.bsm import *
out,var=sys.argv[1:3]; days=float(sys.argv[3]) if len(sys.argv)>3 else 7.; print(aquakin.__file__,var,flush=True)
if var=='as_is': a=mod('adm1')
else:
    y="model: {name: adm1, extends: adm1}\n" if False else "extends: adm1\nmodel: {name: adm1}\n"
    if var in('both_old','no_decay_C'):
        base=mod('adm1'); y+="reactions:\n"+''.join(f"  - name: {r}\n    stoichiometry: {{S_IC: null}}\n" for r in base.reaction_names if 'decay' in r); print([r for r in base.reaction_names if 'decay' in r])
    f=os.path.join(os.path.dirname(os.path.abspath(__file__)),f'adm1_{var}.yaml'); open(f,'w').write(y); a=aquakin.load_model_from_file(f)
b=bsm2_asm1_model(); R={}
def build(feed): p=build_bsm2(b,a,do_control=True); p.add_influent('feed',feed); return p
def pars(p):
    q=bsm2_parameters(b,a)
    if var in('both_old','pka_old'): q=q.at[p.parameter_index('adm1.pKa_IN')].set(8.955)
    return q
def read(p,s,q,k):
    R[k+'state']=s.state; e=evaluate_bsm2(p,s,q); R[k+'bev']=e; R[k+'ev']=p.evaluate(s,q); R[k+'age']=p.sludge_age(s,q); R[k+'gas']=p.digester_gas(s,q)
    for n in ('effluent','disposal_sludge','wastage'):
        try: R[k+'s:'+n]=p.stream(s,n,q)
        except Exception as x: R[k+'s:'+n]=repr(x)[:100]
p=build(bsm2_constant_influent(b)); q=pars(p); t=time.time(); ss=p.steady_state(q,bsm2_warm_start(p)); R['ss']=ss; R['names']=[u+'.'+n for u,e in p.state_names().items() for n in e]; print('steady',bool(ss.converged),ss.method,ss.iterations,float(ss.residual),round(time.time()-t),flush=True)
from aquakin.plant.results import PlantSolution
kw=dict(params=q) if 'params' in PlantSolution.__dataclass_fields__ else {}
read(p,PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,**kw),q,'S.')
def dump():
    from dump import flat
    S={}; [flat(v,k,S) for k,v in R.items()]; pickle.dump([(var,'',None,S,'',[])],open(out,'wb'))
dump()
p=build(load_bsm2_influent('dry',b)); t=time.time(); s=p.solve((0.,days),jnp.linspace(0,days,int(days*96)+1),params=q,y0=bsm2_warm_start(p),integrator=aquakin.IntegratorConfig(max_steps=500_000),**({} if os.environ.get('DEF') else dict(rtol=1e-5,atol=1e-3))); print('solve',round(time.time()-t),flush=True)
read(p,s,q,'D.'); dump(); e=R['D.bev']; print({k:getattr(e,k) for k in('eqi','oci','methane_production','heating_energy','sludge_production','aeration_energy')})
