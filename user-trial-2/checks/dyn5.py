import sys; sys.path.insert(0,'/opt/trial/hidden/five'); sys.path.insert(0,'/opt/trial/users/05_dosing')
from run05 import *
kind=sys.argv[1]
if kind in('fe','ac'):
    p=make(fe_L=3000. if kind=='fe' else 0.,ac_L=1150. if kind=='ac' else 0.,Qw=350.)
    s=p.solve(t_span=(0.,300.),t_eval=jnp.array([0.,100.,200.,300.]),y0=a2o_warm_start(p))
    for i in (1,2,3):
        sol=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[i][None,:],plant=p,params=p.default_parameters()); e=p.evaluate(sol).effluent
        print(kind,float(s.t[i]),{k:round(e[k]['mean'],3) for k in('TP','TN','TSS')},round(float(p.stream(sol,'effluent').C_named('SNH4')[0]),3),flush=True)
else:
    # influent typed through model.influent, XTSS not named
    for tag in ("model.influent",):
        p=build_a2o(M,Q_avg=Q,wastage_flow=350.); f=a2o_influent(M,Q=Q,T=T,overrides=FEED) 
        if tag=='model.influent': f=M.influent({n:float(f.C[0][i]) for i,n in enumerate(M.species) if n!='XTSS' and float(f.C[0][i])!=0},Q=Q,T=T)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); p.add_influent('feed',f); c=p.check().summary(); s=p.steady_state(y0=a2o_warm_start(p))
            r,ev=report(p,s)
        print(tag,'influent XTSS',float(f.C[0][M.species_index['XTSS']]),{k:round(float(r[k]),3) for k in('TP','NH4','TSS','MLSS','sludge','SRT')},ev.notes,[str(x.message)[:160] for x in w],c[:60],flush=True)
