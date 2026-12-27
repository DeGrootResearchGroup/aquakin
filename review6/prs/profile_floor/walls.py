"""Walls: exp, hinge, log barrier (-log(1-u/uw)), power; steepness 5 to 1e4; either or both sides; grid even/uneven/log; min on a point; last cell; NaN beyond or beside. Count where the branch is still far off, and against main and 0.6.0."""
from core import *
rng=np.random.default_rng(11); R=[]
def wall(kind,w):
    if kind=='exp': return lambda u:np.exp(np.minimum(w*(u),500))-1-w*u if 0 else np.exp(np.minimum(w*(u-.3),500))
    if kind=='hinge': return lambda u:w*np.maximum(u-.2,0)
    if kind=='barrier': return lambda u:np.where(u<.5,-.3*np.log(np.maximum(1-u/.5,1e-300)),np.nan)
    if kind=='power': return lambda u:(np.maximum(u,0)/.4)**min(w,60)
for t in range(24000):
    kd=rng.choice(['exp','hinge','barrier','power']); w=10**rng.uniform(.7,4); wl=wall(kd,w); side=rng.choice([1,-1,2]); L=rng.uniform(.8,4); bas=rng.choice(['quad','lin'])
    b_=(lambda u,L=L:1.92*(u/L)**2) if bas=='quad' else (lambda u,L=L:1.92*(np.sqrt(1+(u*3)**2)-1)/(np.sqrt(1+9*L*L)-1))
    F0=(lambda u:b_(u)+wl(u)) if side==1 else (lambda u:b_(u)+wl(-u)) if side==-1 else (lambda u:b_(u)+wl(u)+wl(-u))
    f=lambda x:np.asarray(F0(np.asarray(x,float)),float); xs=np.linspace(-5,5,40001); y=f(xs); m=xs[np.nanargmin(y)]; z=y-np.nanmin(y); i=int(np.nanargmin(y)); up=np.flatnonzero(~(z[i:]<1.92)); dn=np.flatnonzero(~(z[:i]<1.92))
    if not len(up) or not len(dn): continue
    a,b=xs[dn[-1]],xs[i+up[0]]; W=b-a; n=int(rng.integers(5,42)); g=np.linspace(a-rng.uniform(.02,1.5)*W,b+rng.uniform(.02,1.5)*W,n); gk=rng.choice(['even','uneven','onmin','log','edge'])
    if gk=='uneven': g=np.sort(np.r_[g[0],g[-1],rng.uniform(g[0],g[-1],n-2)])
    if gk=='onmin': g=g+(m-g[np.argmin(abs(g-m))])
    if gk=='log': g=g[0]-.5*W+np.geomspace(.5*W,g[-1]-g[0]+.5*W,n)
    if gk=='edge': h=g[1]-g[0]; j=np.searchsorted(g,b); g=g[:min(j+1,n)] if side!=-1 else g[max(np.searchsorted(g,a)-1,0):]   # the wall in the last (first) cell
    if len(g)<5: continue
    try: c,dl=ints(f,g)
    except ValueError: continue
    if not np.isfinite(dl).any(): continue
    low=int((dl<1.92).sum()); cl=np.diff(g); ca=cl[min(max(np.searchsorted(g,a)-1,0),len(cl)-1)]; cb=cl[min(max(np.searchsorted(g,b)-1,0),len(cl)-1)]
    def er(x,tv,c_): return np.nan if x is None else abs(x-tv)
    e={k:[er(v[0],a,ca),er(v[1],b,cb)] for k,v in c.items()}; im=int(np.nanargmin(dl)); R.append((kd,int(side),gk,bas,w,len(g),low,(a,b),c,e,(ca,cb),im,W,g,dl))
A=lambda k:np.array([r[9][k] for r in R]); W=np.array([r[12] for r in R]); C=np.array([r[10] for r in R]); low=np.array([r[6] for r in R]); B,M,O=A('branch')/W[:,None],A('main')/W[:,None],A('old')/W[:,None]
F=lambda c:tuple(None if x is None else round(float(x),3) for x in c)
print('cases',len(R))
for lab,s in(('low>=3',low>=3),('low 1-2',low<3)):
    mx=lambda E:np.nanmax(np.where(np.isnan(E),0,E),1); b,m,o=mx(B)[s],mx(M)[s],mx(O)[s]; nb=np.isnan(B[s]).any(1); nm=np.isnan(M[s]).any(1); no=np.isnan(O[s]).any(1)
    print(lab,int(s.sum()),'closed bounds: mean error/width b/m/o',b.mean().round(4),m.mean().round(4),o.mean().round(4),'99%',[float(np.quantile(q,.99).round(3)) for q in(b,m,o)],'max',[float(q.max().round(3)) for q in(b,m,o)],'open',int(nb.sum()),int(nm.sum()),int(no.sum()))
    over=lambda E:int(((E*W[:,None]>1.001*C)[s]).any(1).sum()); print('    off by more than the bound\'s own cell: branch',over(B),'main',over(M),'0.6.0',over(O),'| branch worse than main by >1% / >5% width',int((b>m+.01).sum()),int((b>m+.05).sum()),'better >5%',int((b<m-.05).sum()),'| worse than 0.6.0 by >5%',int((b>o+.05).sum()))
D=(B*W[:,None])/C; D=np.where(np.isnan(D),0,D)
def show(t,key,sel):
    print(t)
    for i in sorted(np.flatnonzero(sel),key=lambda i:-key[i])[:10]:
        r=R[i]; print(f'  {r[0]} w {r[4]:.0f} side {r[1]} {r[2]} {r[3]} n {r[5]} low {r[6]} cells ({r[10][0]:.2f},{r[10][1]:.2f}): true {F(r[7])} branch {F(r[8]["branch"])} main {F(r[8]["main"])} 0.6.0 {F(r[8]["old"])} dl {np.round(r[14][max(r[11]-3,0):r[11]+4],2).tolist()}')
nz=lambda E:np.nanmax(np.where(np.isnan(E),0,E),1)
show('branch off by most cells, low>=3',D.max(1),low>=3); show('branch off by most cells, low 1-2',D.max(1),low<3); show('worse than main, low>=3',nz(B)-nz(M),low>=3); show('worse than 0.6.0, low>=3',nz(B)-nz(O),low>=3)
