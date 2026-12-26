"""settler.overflow alone vs effluent_mix.out, BOD by hand from the settler's TOP LAYER state and the influent, not effluent_averages:
treated BOD=0.25*(SS+XS+(1-fP)(XBH+XBA)); combined adds 0.65 of the bypassed influent."""
import sys; sys.path.insert(0,'../evaluation')
import aquakin, jax.numpy as jnp, numpy as np
import aquakin.plant.bsm as B, aquakin.plant.bsm.bsm2 as M
a,d=aquakin.load_model('asm1'),aquakin.load_model('adm1')
f=lambda c,k: k*(c['SS']+c['XS']+0.92*(c['XB_H']+c['XB_A']))
for byp in (None,16000.):
    P=M.build_bsm2(a,d,bypass=None if byp is None else M.InfluentBypass(threshold=byp))
    if not P.influents:
        from aquakin.plant.influent import InfluentSeries
        P.add_influent('feed',InfluentSeries.constant(a,Q=20648.,SI=27.2,SS=58.2,XI=92.5,XS=364.,XB_H=50.7,SNH=23.9,SND=5.65,XND=16.1,SALK=7.),to=P.influent_endpoint)
    par=B.bsm2_parameters(a,d); 
    sol=aquakin.PlantSolution(t=jnp.zeros(1),state=P.initial_state()[None],plant=P,params=P._coerce_params(par))
    g=lambda s:({n:float(np.asarray(P.stream(sol,s).C)[0][i]) for i,n in enumerate(a.species)},float(P.stream(sol,s).Q[0]))
    t,Qt=g('settler.overflow'); right=f(t,.25)
    print('bypass',byp,'Qt',Qt,'overflow alone BOD RIGHT',right,'GOT',B.evaluate_bsm2(P,sol,effluent_port='settler.overflow').effluent['BOD'])
    if byp:
        b,Qb=g('bypass_split.bypass'); print('   Qb',Qb,'combined by hand',(f(t,.25)*Qt+f(b,.65)*Qb)/(Qt+Qb),'GOT default',B.evaluate_bsm2(P,sol).effluent['BOD'],'EQI excess on overflow =',2*.4*f(b,1)*Qb/1e3)
