import counter
from common import *
from counter import report
sys.path.insert(0,"../1983"); sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/pr/main')
import common, aquakin.plant as _p
for _n in dir(_p):
    if _n[0]!="_" and _n not in vars(common): setattr(common,_n,getattr(_p,_n))
import mix
from tests import conftest as CF
sm=load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/sbr_decay_model.yaml')
f=CF.make_small_sbr_plant; make=(f.__wrapped__ if hasattr(f,'__wrapped__') else f.__pytest_wrapped__.obj)(sm)
P,y=mix.fbrecycle("d",True)
for rt in(1e-4,1e-6,1e-8):
    run(f"recycle+PI {rt:g}",lambda:P.solve((0.,2.),jnp.asarray([.5,2.]),y0=y,rtol=rt,integrator=IntegratorConfig(max_steps=50000)).state); report("recycle")
    for k in("batch","storage","continuous"):
        Q=make(k,initial_fraction=.45); run(f"sbr {k} {rt:g}",lambda:Q.solve((0.,60.),jnp.asarray([13.,60.]),rtol=rt,integrator=IntegratorConfig(max_steps=50000)).state); report("sbr")
save("two")
