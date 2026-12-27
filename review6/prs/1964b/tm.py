import warnings; warnings.simplefilter("ignore")
import aquakin,sys,dataclasses; from tests.one_unit_plants import one_unit_plant
print(aquakin.__file__)
for edit in ("t_m .1 only","t_m with Q",):
    p=one_unit_plant("primary_clarifier",clock="d").plant; u=p.units["u"]; print({f.name:getattr(u,f.name) for f in dataclasses.fields(u) if f.name in("t_m","volume","Q_norm") or "init" in f.name or "nominal" in f.name})
    u.t_m=.1
    for tag,f in (("live",lambda:p.outputs_at(.05,p.initial_state())),("compile",lambda:p.compile()),("to_spec+from_spec",lambda:type(p).from_spec(p.to_spec())),("constructor",lambda:dataclasses.replace(u))):
        try: f(); print(tag,"ok")
        except Exception as e: print(tag,type(e).__name__,str(e)[:200])
    break
