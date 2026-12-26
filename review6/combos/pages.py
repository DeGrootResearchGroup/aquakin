"""python pages.py <page.md> <outfile.pkl>: run every python block of a v0.6.0 docs page, snapshot every
value a block made, its printed text, its warnings and errors."""
import sys, re, pickle, io, ast, os, warnings, contextlib, traceback, time, tempfile
page, out = sys.argv[1:3]
wd = tempfile.mkdtemp(); 
page = os.path.abspath(page); out = os.path.abspath(out)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(wd)
from dump import flat
import matplotlib; matplotlib.use('Agg')
L = open(page).read().split('\n'); blocks = []; i = 0; skip = False
while i < len(L):
    s = L[i]
    if re.match(r'%\s*skip:\s*next', s): skip = True
    elif re.match(r'%\s*invisible-code-block: python', s):
        i += 1; b = []
        while i < len(L) and L[i].startswith('%'): b.append(L[i][1:]); i += 1
        import textwrap; blocks.append((i, 'inv', textwrap.dedent('\n'.join(b)), False)); continue
    elif s.strip().startswith('```python'):
        ind = len(s)-len(s.lstrip()); i += 1; b = []; n = i
        while not L[i].strip().startswith('```'): b.append(L[i][ind:]); i += 1
        blocks.append((n, 'py', '\n'.join(b), skip)); skip = False
    elif s.strip().startswith('```yaml') or s.strip().startswith('```csv'):
        n = i; i += 1; b = []
        while not L[i].strip().startswith('```'): b.append(L[i]); i += 1
        g = re.match(r'#\s*([\w./-]+\.(yaml|csv))\s*$', b[0]) if b else None
        if g: blocks.append((n, 'py', f"import pathlib as _P; _q=_P.Path({g[1]!r}); _q.parent.mkdir(parents=True, exist_ok=True); _q.write_text({chr(10).join(b[1:])!r})", False))
    i += 1
ns = {'__name__': '__main__'}; res = []
import aquakin; print(aquakin.__file__)
for n, kind, src, sk in blocks:
    if sk: res.append((n, kind, 'SKIP', {}, '', [])); continue
    buf = io.StringIO(); err = None; t0 = time.time()
    with warnings.catch_warnings(record=True) as W, contextlib.redirect_stdout(buf):
        warnings.simplefilter('always')
        try: exec(compile(src, f'{os.path.basename(page)}:{n}', 'exec'), ns)
        except BaseException as e: err = f'{type(e).__name__}: {str(e)[:600]}'
    names = set()
    try:
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store): names.add(node.id)
    except SyntaxError: pass
    snap = {}
    for nm in sorted(names):
        if nm in ns:
            try: flat(ns[nm], nm, snap)
            except Exception as e: snap[nm] = 'DUMPFAIL ' + repr(e)
    res.append((n, kind, err, snap, buf.getvalue(), sorted({f'{w.category.__name__}: {str(w.message)[:300]}' for w in W if 'aquakin' in str(w.filename) or 'Warning' in w.category.__name__})))
    print(n, kind, 'ERR '+err[:200] if err else 'ok', round(time.time()-t0), 's', flush=True)
    pickle.dump(res, open(out, 'wb'))
