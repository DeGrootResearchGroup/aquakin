import sys, pathlib, numpy as np, warnings, pickle
which=sys.argv[1]
if which=="old": sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/e/old")
import aquakin; print(aquakin.__file__)
W=pathlib.Path("/tmp/claude-0/s/454775769116/scratchpad/e/work/specs"); out={}
for d in sorted(W.iterdir()):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            p=aquakin.Plant.from_spec(d/"flowsheet.yaml"); y=np.asarray(p.initial_state())
            T=0.3; sol=p.solve((0.0,T),t_eval=[0.0,T/2,T],rtol=1e-8)
            out[d.name]=(p.named_state(y),p.named_state(np.asarray(sol.state)[-1] if hasattr(sol,'state') else np.asarray(sol.y)[-1]),dict(zip(p.parameter_names(),np.asarray(p.default_parameters()).tolist())))
            print(d.name,"ok",y.size,[str(x.message)[:200] for x in w][:3])
        except Exception as e: print(d.name,"!!",type(e).__name__,str(e)[:700])
pickle.dump(out,open(f"work/{which}.pkl","wb"))
