import sys
from harness import *
warnings.simplefilter("ignore")
import tests.integration.test_operating_parameters as T
sm=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
want=sys.argv[1:]
models={"simple_model":sm}
def model(n):
    if n not in models: models[n]=aquakin.load_model_from_file('/home/user/aquakin/examples/plantwide/models/plantwide_core.yaml') if n=='plantwide_core' else aquakin.load_model(n)
    return models[n]
SP={"primary_clarifier":(0,3),"primary_size":(0,3),"primary_clarifier_constants":(0,3)}
for cid,c in T.CASES.items():
    if want and cid not in want: continue
    if not want and (c.model not in("simple_model",)): continue
    if c.model=="sbr_model": continue
    try:
        pl=c.build(model(c.model)); y=None if c.state is None else c.state(pl)
        names=[n for n in c.names if n not in c.inert]+[n for n in pl.parameter_names() if n.startswith(sm.name+".")][:2]
        t1=SP.get(cid,(0,1.0 if c.model!="simple_model" else 7.0))[1]
        kw={}
        rts=("fwd","rev")
        compare(pl,names,(0.0,t1),[0.0,0.3*t1,t1],y0=y,label=cid,routes=rts, rt=RT if c.model=="simple_model" else 1e-8)
    except Exception as e:
        import traceback; print(cid,"FAILED",type(e).__name__,str(e)[:400]); traceback.print_exc(limit=-3)
