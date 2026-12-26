import aquakin,numpy as np,jax.numpy as jnp,re,warnings,inspect
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {str(r)[:1500]}', [str(x.category.__name__)+': '+str(x.message)[:360] for x in w] or '',flush=True)
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:550]}',flush=True)
m=aquakin.load_model('precipitation_metal_phosphate_equilibrium')
def eq(pH,T_):
    C=m.concentrations({'S_Fe3':2.0,'S_PO4':2.0}); c=m.default_conditions().with_(pH=pH,T=T_)
    r=m.precipitation_equilibrium(C,c); return float(np.array(r)[2])*31
T('eq',lambda:[(p,t,round(eq(p,t),3)) for t in (293.15,298.15) for p in (6.,7.)])
k=aquakin.load_model('precipitation_metal_phosphate')
def kin(pH,T_):
    r=aquakin.BatchReactor(k,k.default_conditions().with_(pH=pH,T=T_)); return round(float(r.solve(k.concentrations({'S_Fe3':2.0,'S_PO4':2.0}),t_span=(0.,100.)).C_named('S_PO4')[-1])*31,3)
T('kin',lambda:[(p,kin(p,293.15)) for p in (6.,7.)])
import aquakin.plant as P; from aquakin.plant import bsm
a=aquakin.load_model('asm1')
# influent T warning claims
T('unknown header',lambda:(open('i.csv','w').write('t,Q,SNH,SNN\n0,1,2,3\n1,1,2,3\n'),P.read_influent_csv('i.csv',a))[1])
T('dup header',lambda:(open('i.csv','w').write('t,Q,SNH,SNH\n0,1,2,3\n1,1,2,3\n'),P.read_influent_csv('i.csv',a))[1])
T('no Q',lambda:(open('i.csv','w').write('t,SNH\n0,1\n1,1\n'),P.read_influent_csv('i.csv',a))[1])
T('MLD',lambda:(open('i.csv','w').write('t [d],Q [MLD],SNH [mg/L]\n0,1,3\n1,1,3\n'),P.read_influent_csv('i.csv',a))[1])
T('m3/h',lambda:(open('i.csv','w').write('t [h],Q [m3/h],SNH [kg/m3]\n0,1,.003\n24,1,.003\n'),(lambda s:(s.t,s.Q,s.C[0]))(P.read_influent_csv('i.csv',a)))[1])
def bs(f,params=None):
    p=bsm.build_bsm1(a); p.add_influent('feed',f); s=p.steady_state(params=params); return bool(s.converged),round(p.named_state(s.state)['tank5']['SNH'],2)
F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
T('bsm1 textbook .46',lambda: bs(a.influent(F,Q=18446.),a.default_parameters()))
T('cost',lambda: aquakin.operating_cost(energy_kwh_per_d=1.,methane_kg_per_d=1.,co2e_per_d=1.))
T('characterize',lambda:(lambda s:dict(zip(a.species,map(float,s.C[0]))))(P.characterize_influent(a,flow=18446.0, total_cod=420.0, tkn=40.0,ammonia=28.0, alkalinity=330.0)) if hasattr(P,'characterize_influent') else None)
T('charac tkn low',lambda:P.characterize_influent(a,flow=1.,total_cod=420.0, tkn=29.0,ammonia=28.0) and 1)
T('derived tkn',lambda:float(np.ravel(aquakin.derived_TKN(P.characterize_influent(a,flow=1., total_cod=420.0, tkn=40.0,ammonia=28.0).C,a))[0]))
T('spec format',lambda:(lambda p:(p.add_influent('feed',a.influent(F,Q=18446.)),p.to_spec()))(bsm.build_bsm1(a))[1])
# monotone settings of a splitter clip etc
T('evalrange const',lambda:P.SetpointSplitter('s',a,{'w':-5.},remainder_port='r'))
T('A2O dose fe',lambda:inspect.getsource(P.FerricDose)[:900])
T('two units mismatch',lambda: a.influent({'SNH':1.},Q=1.,units={'SNH':'mol/m3'}))
T('no FutureWarning',lambda: P.Plant('x'))
ev=__import__('aquakin.core.time_expr',fromlist=['x']); T('functions',lambda: sorted(ev.FUNCTIONS))
T('wrt_initial',lambda:'XBA' in a.species)
import aquakin.study as S
T('design_summary',lambda:aquakin.design_summary(kla=240.0, volume=1333.0, system=P.AerationSystem(depth=4.5)).report())
