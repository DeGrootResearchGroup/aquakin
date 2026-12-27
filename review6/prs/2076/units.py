import aquakin.plant as P,inspect
for n in dir(P):
    c=getattr(P,n)
    if inspect.isclass(c) and hasattr(c,'compute_outputs'): print(n,[k for k,q in inspect.signature(c).parameters.items() if q.default is q.empty])
