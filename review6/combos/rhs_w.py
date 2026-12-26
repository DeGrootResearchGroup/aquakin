"""0.6.0: write specs of builder plants, warm-start RHS, streams, signals. """
import sys,os,pickle,pathlib; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; import reg3; print(aquakin.__file__)
from aquakin.plant.bsm import *
from aquakin.plant import bsm as B
D=pathlib.Path(__file__).parent/'rhs6'; D.mkdir(exist_ok=True)
def go(n,p,y,q=None):
    d=D/n; d.mkdir(exist_ok=True); q=p.default_parameters() if q is None else q
    r=dict(y=np.asarray(y),q=np.asarray(q),pn=p.parameter_names(),names=p.state_names(),streams=p.list_streams())
    r['dy']={t:np.asarray(p.derivative(y,q,t=t)) for t in (0.,1.3)}; r['out']={t:{'.'.join(k):(float(v.Q),np.asarray(v.C)) for k,v in p.outputs_at(jnp.asarray(t),y,q).items()} for t in (0.,1.3)}
    try: p.to_spec(d/'flowsheet.yaml')
    except Exception as e: r['spec']=repr(e); print(n,'SPEC',repr(e)[:300])
    pickle.dump(r,open(d/'r.pkl','wb')); print(n,'ok',flush=True)
m=mod('asm1'); a=mod('adm1')
p=build_bsm1(m); p.add_influent('feed',load_bsm1_influent('dry',m)); go('bsm1',p,bsm1_warm_start(p))
p=build_bsm1_closed_loop(m,sensors='benchmark'); p.add_influent('feed',load_bsm1_influent('rain',m),to=p.influent_endpoint); go('bsm1cl',p,bsm1_warm_start(p))
b=bsm2_asm1_model()
for k,kw in dict(bsm2={},bsm2do=dict(do_control=True)).items():
    p=build_bsm2(b,a,**kw); p.add_influent('feed',load_bsm2_influent('dry',b)); go(k,p,bsm2_warm_start(p),bsm2_parameters(b,a))
for mn in('asm2d',):
    M_=mod(mn); p=build_a2o(M_); p.add_influent('feed',a2o_influent(M_)); go('a2o',p,a2o_warm_start(p)); p=build_a2o(M_,ferric=FerricDose(flow=10.)); p.add_influent('feed',a2o_influent(M_)); go('a2ofe',p,a2o_warm_start(p))
p=reg3.dig(); go('dig',p,p.initial_state())
