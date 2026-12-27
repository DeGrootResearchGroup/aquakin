import warnings; warnings.simplefilter('ignore')
import aquakin,aquakin.plant,aquakin.plant.bsm,aquakin.study,inspect,json,sys,pkgutil,importlib
out={}
mods=[m for m in ("aquakin","aquakin.plant","aquakin.plant.bsm","aquakin.study","aquakin.plant.influent","aquakin.plant.characterize","aquakin.plant.takacs","aquakin.plant.sbr","aquakin.plant.sensor","aquakin.utils")]
for m in mods:
    try: M=importlib.import_module(m)
    except Exception: continue
    for n in dir(M):
        if n.startswith('_'): continue
        o=getattr(M,n)
        if not (inspect.isclass(o) or inspect.isfunction(o)) or not getattr(o,'__module__','').startswith('aquakin'): continue
        def add(k,f):
            try: ps=inspect.signature(f).parameters.values()
            except Exception: return
            out[k]=[(p.name,p.default is not p.empty) for p in ps if p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD)]
        add(f"{o.__module__.split('.')[1] if '.' in o.__module__ else ''}:{o.__qualname__}",o)
        if inspect.isclass(o):
            for a,f in vars(o).items():
                if not a.startswith('_') and (inspect.isfunction(f) or isinstance(f,(classmethod,staticmethod))): add(f"{o.__qualname__}.{a}",getattr(o,a))
json.dump(out,open(f"1875/{sys.argv[1]}.json","w"))
print(sys.argv[1],len(out))
