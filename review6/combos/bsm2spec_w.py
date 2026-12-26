"""0.6.0: BSM2 project from its own template + its saved studies list"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.study import new_project; import pathlib,shutil,pickle
from aquakin.plant.bsm import *
D=pathlib.Path(__file__).parent/'tmpl6'; shutil.rmtree(D,ignore_errors=True); D.mkdir()
for k in('bsm1','bsm2'):
    new_project(D/k,k); p=aquakin.Plant.from_spec(D/k/'flowsheet.yaml'); y=bsm1_warm_start(p) if k=='bsm1' else bsm2_warm_start(p); q=p.default_parameters()
    d=pathlib.Path(__file__).parent/'rhs6'/('tmpl_'+k); d.mkdir(exist_ok=True); shutil.copytree(D/k,d,dirs_exist_ok=True)
    pickle.dump(dict(y=np.asarray(y),q=np.asarray(q),pn=p.parameter_names(),names=p.state_names(),streams=p.list_streams(),dy={t:np.asarray(p.derivative(y,q,t=t)) for t in(0.,1.3)},out={t:{'.'.join(kk):(float(v.Q),np.asarray(v.C)) for kk,v in p.outputs_at(jnp.asarray(t),y,q).items()} for t in(0.,1.3)}),open(d/'r.pkl','wb')); print(k,'ok')
