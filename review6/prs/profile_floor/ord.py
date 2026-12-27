"""Ordinary (parabolic, skewed, cubic, log) profiles: how often and how far is the branch worse than main? By grid kind and noise. Plus two variants of the rule: clip (depth cut to the bound, not to 0)."""
from core import *; import types
rng=np.random.default_rng(5)
def variant():
    import ast
    src=open(S+'pr/pf/aquakin/integrate/profile.py').read(); a='return max(0.0, depth) if depth <= delta_loss[imin] - min(left, right) else 0.0'; assert a in src
    src=src.replace(a,'return max(0.0, min(depth, delta_loss[imin] - min(left, right)))'); tr=ast.parse(src); ns={'np':np,'warnings':warnings}
    for n in tr.body:
        if isinstance(n,ast.FunctionDef) and n.name in('_lin_cross','_parabola','_line_at','_profile_floor','_quad_cross','_interp_ci'): exec(compile(ast.Module([n],[]),'v','exec'),ns)
    return ns['_interp_ci'],ns['_profile_floor']
T['clip']=variant()
def f0(c,q): return lambda u:1.92*(u**2+q*np.abs(u)**3)*np.exp(-c*np.tanh(u/2))
def grids(W,kind):
    a=-1-rng.uniform(.2,1); b=1+rng.uniform(.2,1); n=int(rng.choice([7,9,11,15,21]))
    if kind=='even': return np.linspace(a,b,n)
    if kind=='log': return -4+np.geomspace(4+a,4+b,n)   # parameter about 4 sd above 0
    if kind=='refined': c=rng.uniform(-.2,.2); h=rng.uniform(.05,.4); return np.unique(np.round(np.r_[np.linspace(a,b,n),np.linspace(c-h,c+h,5)],12))
    if kind=='random': return np.sort(rng.uniform(a,b,n))
W=2.
for kind in('even','log','refined','random'):
    for nz in(0.,1e-6,1e-4,1e-3,1e-2):
        E=[]; ex=None
        for _ in range(3000):
            f=f0(rng.uniform(-.8,.8),rng.choice([0,.3])); (a,b),_y=true(f,-4,4,n=8001); g=grids(W,kind); c,dl=ints(f,g,noise=rng.normal(size=len(g))*nz)
            if (dl<1.92).sum()<3 : continue
            e=[max(abs((x if x is not None else 9)-a),abs((y if y is not None else 9)-b))/(b-a) for x,y in(c[k] for k in('branch','main','old','clip'))]
            if any(v>3 for v in e): continue
            E.append(e); 
            if ex is None or e[0]-e[1]>ex[0]: ex=(e[0]-e[1],(round(a,3),round(b,3)),{k:tuple(round(v,3) for v in c[k]) for k in c},g.round(3).tolist())
        E=np.array(E); print(f'{kind} noise {nz:g} n {len(E)}: mean b/m/old/clip',E.mean(0).round(4),'max',E.max(0).round(3),'worse than main >1% / >5% of the width: branch',int((E[:,0]>E[:,1]+.01).sum()),int((E[:,0]>E[:,1]+.05).sum()),'clip',int((E[:,3]>E[:,1]+.01).sum()),int((E[:,3]>E[:,1]+.05).sum()),flush=True)
        if ex[0]>.03: print('     worst',ex)
