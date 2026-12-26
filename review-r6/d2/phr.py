import inspect,re,importlib,aquakin
seen=set()
for mn in ['aquakin','aquakin.plant','aquakin.study','aquakin.integrate']:
    m=importlib.import_module(mn)
    for n in m.__all__ if hasattr(m,'__all__') else dir(m):
        o=getattr(m,n)
        L=[(n,o)]
        if inspect.isclass(o): L+=[(n+'.'+k,v) for k,v in vars(o).items() if k[0]!='_' and callable(v)]
        for q,f in L:
            d=inspect.getdoc(f) if callable(f) else None
            if not d or id(f) in seen: continue
            seen.add(id(f))
            t=re.sub(r'\s+',' ',d)
            for s in re.split(r'(?<=[.;:]) ',t):
                if re.search(r'\bignored\b|no effect|only used|is not (converted|checked)|must match|never |does not raise|silently|per day|in days|(?<![\w])Kelvin|kelvin|Celsius|°C',s): print(q,'|',s[:300])
