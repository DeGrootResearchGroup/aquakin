import inspect, aquakin, aquakin.plant as P
for n in ('CSTRUnit',): print(n, inspect.signature(getattr(aquakin,n)))
for n in sorted(P.__all__):
    o=getattr(P,n)
    if inspect.isclass(o) or inspect.isfunction(o):
        try: print(n, inspect.signature(o))
        except Exception: pass
for n in dir(aquakin.Plant):
    if not n.startswith('_') and callable(getattr(aquakin.Plant,n)): print('Plant.'+n, inspect.signature(getattr(aquakin.Plant,n)))
