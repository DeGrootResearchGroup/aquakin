"""python cmp.py old.pkl new.pkl [rtol]: differences block by block."""
import sys, pickle, numpy as np
a, b = (pickle.load(open(p, 'rb')) for p in sys.argv[1:3]); rt = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
print(len(a), len(b))
import re
def norm(x):
    return re.sub(r"'(sha256|recipe)': '\w+'|0\.6\.0(\+\w+)?",'',str(x))
for (n, k, e1, s1, o1, w1), (_, _, e2, s2, o2, w2) in zip(a, b):
    H = []
    if e1 != e2: H.append(f'  ERR old={e1}\n      new={e2}')
    if o1 != o2:
        for x, y in zip(o1.split('\n'), o2.split('\n')):
            if x != y: H.append(f'  OUT - {x[:220]}\n      + {y[:220]}')
    if w1 != w2:
        for x in set(w1)-set(w2): H.append('  WARN gone: '+x[:300])
        for x in set(w2)-set(w1): H.append('  WARN new: '+x[:300])
    D = []
    for p in s1:
        if p not in s2: D.append((1, f'  GONE {p}')); continue
        x, y = s1[p], s2[p]
        if isinstance(x, (float, np.ndarray)) and isinstance(y, (float, np.ndarray)):
            x, y = np.asarray(x, float), np.asarray(y, float)
            if x.shape != y.shape: D.append((9, f'  SHAPE {p} {x.shape} {y.shape}')); continue
            if x.size == 0: continue
            sc = np.nanmax(np.abs(x)) if np.isfinite(x).any() else 1
            with np.errstate(all='ignore'):
              d = np.abs(x-y); nanm = (np.isnan(x) != np.isnan(y)).any(); r = np.nanmax(np.where(d > 1e-3*rt*sc+1e-12, d/np.maximum(np.maximum(np.abs(x), np.abs(y)),1e-300), 0)) if np.isfinite(d).any() else 0
            if nanm or r > rt:
                j = np.unravel_index(np.nanargmax(np.where(d > 1e-3*rt*sc+1e-12, d/np.maximum(np.maximum(np.abs(x), np.abs(y)),1e-300), 0)), x.shape) if x.shape else ()
                D.append((float(r), f'  {p} rel {r:.2e} at {j}: {x[j]:.8g} -> {y[j]:.8g}' + (' NANMISMATCH' if nanm else '')))
        elif norm(x) != norm(y): D.append((.5, f'  STR {p}: {str(x)[:160]!r} -> {str(y)[:160]!r}'))
    new = [p for p in s2 if p not in s1 and not p.split('.')[-1].split('[')[0] in ('params','boundary_flux','switch_states','fluxes','time_unit')]
    D.sort(key=lambda z: -z[0])
    H += [d for _, d in D[:80]] + ([f'  ... {len(D)-14} more'] if len(D) > 14 else [])
    if new: H.append(f'  NEWFIELDS {len(new)}: {new[:6]}')
    if H: print(f'--- line {n} {k}'); print('\n'.join(H))
