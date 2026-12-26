"""Run case functions, snapshot what they return (same record format as pages.py, read by cmp.py)."""
import sys, os, pickle, io, warnings, contextlib, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump import flat
def main(cases):
    out = sys.argv[1]; only = sys.argv[2:]
    import aquakin; print(aquakin.__file__, flush=True); res = []
    for f in cases:
        if only and f.__name__ not in only: continue
        t0 = time.time(); err = None; r = {}; buf = io.StringIO()
        with warnings.catch_warnings(record=True) as W, contextlib.redirect_stdout(buf):
            warnings.simplefilter('always')
            try: f(r)
            except BaseException as e: err = f'{type(e).__name__}: {str(e)[:900]}'; tb = traceback.format_exc()
        snap = {}
        for k, v in r.items(): flat(v, k, snap)
        res.append((f.__name__, f.__doc__ or '', err, snap, buf.getvalue(), sorted({f'{w.category.__name__}: {str(w.message)[:500]}' for w in W})))
        print(f.__name__, 'ERR '+err[:300] if err else 'ok', len(snap), round(time.time()-t0), 's', flush=True)
        pickle.dump(res, open(out, 'wb'))
def obs(p, sol, r, key='', streams=(), ev=True, mb=True, age=True, **es):
    """What a user reads after a solve."""
    import aquakin
    def tr(n, g):
        try: r[key+n] = g()
        except Exception as e: r[key+n] = f'EXC {type(e).__name__}: {str(e)[:300]}'
    r[key+'state'] = sol.state
    if hasattr(sol, 't'): r[key+'t'] = sol.t
    for s in streams: tr('s:'+s, lambda: p.stream(sol, s))
    if mb and hasattr(sol, 't'): tr('mb', lambda: p.mass_balance(sol))
    if ev: tr('ev', lambda: p.evaluate(sol, settings=aquakin.EvaluationSettings(indices=True, grid_factor=0.1, cost_factors=aquakin.CostFactors(), **es)))
    if age and hasattr(sol, 't'): tr('age', lambda: p.sludge_age(sol))
