"""Run on the checkout: open every flowsheet.yaml and run/ folder 0.6.0 wrote, solve as 0.6.0 did, compare with 0.6.0's numbers.
RIGHT = 0.6.0's saved numbers unless a changelog entry explains the change."""
import sys, os, pickle, numpy as np, pathlib, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aquakin, jax.numpy as jnp; print(aquakin.__file__); D = pathlib.Path(os.path.dirname(os.path.abspath(__file__)))/'files6'
def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape: return f'SHAPE {a.shape} {b.shape}'
    s = np.nanmax(np.abs(a), axis=0, initial=0)+1e-9; return float(np.nanmax(np.abs(a-b)/s, initial=0))
def dd(a, b, p='', out=None):
    out = {} if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a: dd(a[k], b.get(k), p+'/'+str(k), out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if abs(a-b) > 1e-4*max(abs(a), abs(b), 1e-9): out[p] = (a, b)
    elif a != b: out[p] = (a, b)
    return out
for d in sorted(D.iterdir()):
    if not (d/'rec.pkl').exists() or (len(sys.argv) > 2 and not any(a in d.name for a in sys.argv[2:])): continue
    r = pickle.load(open(d/'rec.pkl', 'rb')); print('==', d.name, flush=True)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try:
            sr = aquakin.load_results(d/'run')
            for n, (Q, C) in r['S'].items():
                try: g = sr.read('streams', columns=n+'.*'); print('   saved', n, {k: (type(v).__name__) for k, v in g.items()}) if d.name.endswith('c01_const_0') else None; c = g['columns'] if isinstance(g['columns'], dict) else g['values']; print('   saved', n, rel(Q, c[n+'.Q']))
                except Exception as e: print('   saved', n, 'EXC', repr(e)[:200])
        except Exception as e: print('   LOAD EXC', repr(e)[:300])
        try:
            p = aquakin.Plant.from_spec(d/'flowsheet.yaml'); y0 = r['y0']
            if y0 is not None:
                nm = {}; i = 0; new = p.state_names()
                if list(new) != list(r['names']) or any(tuple(new[u]) != tuple(r['names'][u]) for u in r['names']): print('   NAMES DIFFER', {u: len(v) for u, v in r['names'].items()}, {u: len(v) for u, v in new.items()})
            if y0 is None or len(y0) == sum(map(len, p.state_names().values())):
                s = p.solve(r['t_span'], r['t_eval'], y0=y0); print('   resolve state', rel(r['state'], s.state)); x = p.list_streams()
                for n in r['S']: q = p.stream(s, n); print('   resolve', n, rel(r['S'][n][0], q.Q), rel(r['S'][n][1], q.C))
                if isinstance(r['ev'], dict): print('   ev', dd(r['ev'], p.evaluate(s).as_dict()))
        except Exception as e: print('   SPEC EXC', type(e).__name__, str(e)[:500])
    for w in sorted({f'{w.category.__name__}: {str(w.message)[:260]}' for w in W}): print('   W', w)
