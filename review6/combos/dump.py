"""Flatten any namespace value to {path: numbers/str} (shared by the regression scripts)."""
import dataclasses, numpy as np, numbers
def flat(v, path='', out=None, depth=0, seen=None):
    out = {} if out is None else out; seen = seen or set()
    if depth > 6 or len(out) > 60000: return out
    t = type(v)
    if v is None or isinstance(v, (bool, str)): out[path] = v; return out
    if isinstance(v, numbers.Number): out[path] = float(v) if not isinstance(v, complex) else str(v); return out
    if hasattr(v, 'dtype') and hasattr(v, 'shape'):
        a = np.asarray(v)
        if a.dtype.kind in 'fiub': out[path] = a.astype(float)
        else: out[path] = str(a.tolist())[:2000]
        return out
    if id(v) in seen: return out
    seen = seen | {id(v)}
    if isinstance(v, dict):
        for k, x in v.items(): flat(x, f'{path}[{k}]', out, depth+1, seen)
        return out
    if isinstance(v, (list, tuple)):
        if len(v) and all(isinstance(x, numbers.Number) for x in v): out[path] = np.asarray(v, float); return out
        for i, x in enumerate(v[:200]): flat(x, f'{path}[{i}]', out, depth+1, seen)
        return out
    mod = t.__module__
    if mod.startswith('aquakin'):
        n = t.__name__
        if n in ('CompiledModel','Plant') or 'Unit' in n: 
            if n=='Plant': 
                try: out[path+'.spec']=v.to_spec() if callable(getattr(v,'to_spec',None)) else ''
                except Exception as e: out[path+'.spec']=f'EXC {type(e).__name__}'
            return out
        if dataclasses.is_dataclass(v):
            for f in dataclasses.fields(v):
                if f.name.startswith('_') or f.name in ('model','plant'): continue
                try: flat(getattr(v, f.name), f'{path}.{f.name}', out, depth+1, seen)
                except Exception as e: out[f'{path}.{f.name}'] = f'EXC {type(e).__name__}'
        else:
            for k, x in getattr(v, '__dict__', {}).items():
                if k.startswith('_') or k in ('model','plant'): continue
                flat(x, f'{path}.{k}', out, depth+1, seen)
        for m in ('summary',):
            if callable(getattr(v, m, None)):
                try:
                    s = getattr(v, m)()
                    if isinstance(s, str): out[path+'.summary()'] = s
                except Exception as e: out[path+'.summary()'] = f'EXC {type(e).__name__}: {e}'
    elif mod.startswith('pandas'):
        try:
            for c in v.columns: out[f'{path}.{c}'] = np.asarray(v[c]) if v[c].dtype.kind in 'fi' else str(list(v[c]))[:3000]
        except Exception: pass
    return out
