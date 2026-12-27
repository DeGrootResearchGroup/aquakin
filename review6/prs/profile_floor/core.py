import ast,warnings,numpy as np
warnings.simplefilter('ignore'); S='/tmp/claude-0/s/258095737608/scratchpad/'
def load(t):
    src=open(S+t+'/aquakin/integrate/profile.py').read(); tr=ast.parse(src); ns={'np':np,'warnings':warnings}
    for n in tr.body:
        if isinstance(n,ast.FunctionDef) and n.name in('_lin_cross','_parabola','_line_at','_profile_floor','_quad_cross','_interp_ci'): exec(compile(ast.Module([n],[]),t,'exec'),ns)
    return ns['_interp_ci'],ns.get('_profile_floor')
T={k:load(v) for k,v in dict(branch='pr/pf',main='pr/drbase',old='r6/v060').items()}
def true(f,a,b,d=1.92,n=400001):
    "f over [a,b] finely; min anywhere in the range; bounds None where not crossed; the interval round the global minimum"
    x=np.linspace(a,b,n); y=f(x); i=int(np.nanargmin(y)); y=y-y[i]; lo=np.flatnonzero(y[:i]>=d); hi=np.flatnonzero(y[i:]>=d)
    return (x[lo[-1]] if len(lo) else None, x[i+hi[0]] if len(hi) else None),y
def ints(f,g,d=1.92,noise=None):
    y=f(g)+(0 if noise is None else noise); dl=y-np.nanmin(y); return {k:v[0](g,dl,d) for k,v in T.items()},dl
