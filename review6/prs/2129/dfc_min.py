"""Default design_from_candidates, subset ['a'], nuisance d never seen / c and d seen only as a sum. RIGHT: every pair by hand algebra."""
import itertools,warnings,numpy as np,aquakin; warnings.simplefilter('ignore'); print(aquakin.__file__)
def info_a(rows):  # information on a, nuisances projected out
    a=rows[:,0]; N=rows[:,1:]; return a@(a-N@np.linalg.lstsq(N,a,rcond=None)[0])
for name,J in (('d never seen',np.array([[1.,0,0],[2,1,0],[1,-1,0],[0,2,0]])),('c,d only as c+d',np.array([[1.,0,0],[2,1,1],[1,-1,-1],[0,2,2]])),('all determined',np.array([[1.,0,0],[2,1,0],[1,-1,1],[0,2,1]]))):
    F=np.array([np.outer(j,j) for j in J]); al={s:info_a(J[list(s)]) for s in itertools.combinations(range(4),2)}; b=max(al,key=al.get)
    for c in ('D','A'):
        w=np.log(al[b]) if c=='D' else 1/al[b]
        for meth in ('auto','relaxed','greedy','exchange'):
            try: o=aquakin.design_from_candidates(F,budget=2,names=['a','c','d'],criterion=c,subset=['a'],method=meth); g=(o.selected,round(o.value,6),'bound',o.bound)
            except Exception as e: g=type(e).__name__+': '+str(e)
            print(f'{name:16} {c} {meth:9} GOT',g,'| RIGHT',b,round(w,6))
