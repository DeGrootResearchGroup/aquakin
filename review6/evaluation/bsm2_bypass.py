"""BSM2 with an influent bypass (threshold below the flow so 20 % bypasses), read at its start state (one saved time; no solve needed).
evaluate_bsm2(effluent_port="settler.overflow") scores the treated stream alone. RIGHT: effluent_quality_index and
0.25*(SS+XS+0.92*(XB_H+XB_A)) of settler.overflow; and evaluate's SRT against solids by hand/plant.sludge_age."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant.bsm import *
import aquakin.plant.bsm as B
from aquakin.plant.metrics import effluent_quality_index, effluent_averages
a,d=aquakin.load_model('asm1'),aquakin.load_model('adm1')
from aquakin.plant.bsm.bsm2 import *
import aquakin.plant.bsm.bsm2 as M
P=M.build_bsm2(a,d,bypass=M.InfluentBypass(threshold=16000.))
from aquakin.plant.influent import InfluentSeries
if not P.influents: P.add_influent('feed',InfluentSeries.constant(a,Q=20648.,SI=27.2,SS=58.2,XI=92.5,XS=364.,XB_H=50.7,SNH=23.9,SND=5.65,XND=16.1,SALK=7.),to=P.influent_endpoint)
par=B.bsm2_parameters(a,d)
sol=aquakin.PlantSolution(t=jnp.zeros(1),state=P.initial_state()[None],plant=P,params=P._coerce_params(par))
eff=P.stream(sol,'settler.overflow'); pa=P._params_for_unit('tank1',sol.params)
for port in (None,'settler.overflow'):
    e=B.evaluate_bsm2(P,sol,effluent_port=port); s=P.stream(sol,port or 'effluent'); 
    print(port,'GOT EQI',e.eqi,'BOD',e.effluent['BOD'],'COD',e.effluent['COD'],'| plain 0.25 weighting of that stream alone: EQI',effluent_quality_index(s,params=pa),effluent_averages(s,params=pa)['BOD'])
ev=P.evaluate(sol); print('GOT evaluate SRT',ev.sludge['SRT'],'sludge_age',P.sludge_age(sol).SRT); print(P.sludge_age(sol).summary())
