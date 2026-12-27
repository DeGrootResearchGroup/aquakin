"""Tighter rules on the same shapes: 'cell' = the bound of the cell the parabola's vertex lies in, not the lower of both; 'cross' = in that cell, where the two lines cross (the lowest a convex profile can be). A deeper parabola gives depth 0 in all."""
import core; from core import *; import ast
def mk(body):
    src=open(S+'pr/pf/aquakin/integrate/profile.py').read(); a='return max(0.0, depth) if depth <= delta_loss[imin] - min(left, right) else 0.0'; assert a in src
    src=src.replace(a,body); tr=ast.parse(src); ns={'np':np,'warnings':warnings}
    for n in tr.body:
        if isinstance(n,ast.FunctionDef) and n.name in('_lin_cross','_parabola','_line_at','_profile_floor','_quad_cross','_interp_ci'): exec(compile(ast.Module([n],[]),'v','exec'),ns)
    return ns['_interp_ci'],None
T['cell']=mk('vl = -b / (2 * a) < grid[imin]\n    return max(0.0, depth) if depth <= delta_loss[imin] - (left if vl else right) else 0.0')
T['cross']=mk('''vl = -b / (2 * a) < grid[imin]
    s = -1 if vl else 1
    p, q, r = imin + 2 * s, imin + s, imin - s
    lo = left if vl else right
    if 0 <= p < len(grid) and np.isfinite(delta_loss[p]):
        x0, x1 = grid[imin], grid[q]
        y0 = _line_at(grid, delta_loss, p, q, imin); y1 = _line_at(grid, delta_loss, r, imin, q)
        d0, dq = delta_loss[imin], delta_loss[q]
        if np.isfinite(y1):  # lines (x0,d0)-(x1,y1) and (x0,y0)-(x1,dq)
            den = (d0 - y0) + (dq - y1)
            if den > 0: f = (d0 - y0) / den; lo = max(lo, d0 + (y1 - d0) * f)
    return max(0.0, depth) if depth <= delta_loss[imin] - lo else 0.0''')
if __name__=='__main__':
    V=['branch','cell','cross','main','old']
    w=open('walls.py').read().split('A=lambda k:')[0].replace('from core import *',''); exec(w)
    even=np.array([r[2] in('even','onmin','edge') for r in R]); low=np.array([r[6] for r in R]); Wd=np.array([r[12] for r in R]); err={k:np.nanmax(np.c_[np.zeros(len(R)),np.array([r[9][k] for r in R])],1)/Wd for k in V}
    for lab,s in(('even grid, low>=3',even&(low>=3)),('other grids, low>=3',~even&(low>=3)),('low 1-2',low<3)):
        print('WALLS',lab,int(s.sum()),{k:(float(err[k][s].mean().round(4)),'>5% worse than 0.6.0',int((err[k][s]>err['old'][s]+.05).sum()),'>5% worse than main',int((err[k][s]>err['main'][s]+.05).sum())) for k in V})
    i=np.flatnonzero(even&(low>=3)); i=i[np.argsort(-(err['branch']-err['old'])[i])][:12]
    for j in i: r=R[j]; print('  ',r[0],f'w {r[4]:.0f}',r[1],r[2],'n',r[5],'low',r[6],'true',np.round(r[7],3),{k:tuple(None if x is None else round(float(x),3) for x in r[8][k]) for k in V},np.round(r[14][max(r[11]-3,0):r[11]+4],2).tolist())
    o=open('rnd.py').read().split('print(len(R))')[0].replace('from core import *; import sys','import sys').replace("e['old'],cell","e['old'],cell"); o=o.replace('R.append((k,','X.append([e[v] for v in V]); R.append((k,').replace('R=[]','R=[]; X=[]'); sys_argv=None; exec(o)
    X=np.minimum(np.array(X),1); kk=np.array([r[0] for r in R]); low=np.array([r[4] for r in R])
    for q in sorted(set(kk)): z=(kk==q)&(low>=3); print('RANDOM',q,int(z.sum()),dict(zip(V,X[z].mean(0).round(4).tolist())),'worse than main >1%:',[int((X[z][:,c]>X[z][:,3]+.01).sum()) for c in(0,1,2)])
