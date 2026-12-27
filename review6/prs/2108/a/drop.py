"""Drop chosen entries from the backward pattern itself (recoloured without them; the guard at the start silenced), then: neighbours of huge size, a clock at 1e8, the time column, a stiff neighbour. RIGHT: dense."""
from hide import *
import equinox as eqx
from aquakin.integrate.colored_jacobian import greedy_color
DROP=[]; KEEP=[False]
CM=colored.ColoredJacobianManager; _bg=CM._build_and_guard
def bg(self,rhs,y,**k):
    rf,n,ok=_bg(self,rhs,y,**k)
    if 'adjoint' not in k['context'] or not DROP: return rf,n,ok
    P=np.array(rf.pattern)>0
    for i,j in DROP: assert P[i,j],(i,j,'not in the pattern'); P[i,j]=False
    c=np.asarray(rf.color_of) if KEEP[0] else greedy_color(P); S=np.zeros((P.shape[0],int(c.max())+1)); S[np.arange(len(c)),c]=1.
    if hasattr(rf,'colouring'): raise SystemExit('fields '+str(rf))
    return dataclasses.replace(rf,seed_matrix=jnp.asarray(S),color_of=jnp.asarray(c),pattern=jnp.asarray(P,dtype=rf.pattern.dtype)),int(c.max())+1,True
CM._build_and_guard=bg; CM._adjoint_pattern_covers=lambda self,*a,**k:True
inner=lambda k=.2:(lambda t,s,d:d.at[M].add(-k*s[X]*s[M]))
D={}
def add(n,build,drops,**k):
    def f(l): DROP[:]=drops; go(l,build,**k); DROP.clear()
    D[n]=f
add('drop M<-X alone',lambda:mk(inner()),[(M,X)])
for B in(1e6,1e10,1e12): add(f'drop M<-X, neighbour {B:g}, output M',lambda B=B:mk(inner(),extra=big(B)),[(M,X)])
for B in(1e6,1e10): add(f'drop M<-X, neighbour {B:g}, output M+neighbour',lambda B=B:mk(inner(),extra=big(B)),[(M,X)],out=lambda p,s:s[M]+s[p._state_layout['big'][0]])
for t0 in(1e4,1e8): add(f'drop M<-X, clock {t0:g}',lambda:mk(inner()),[(M,X)],t0=t0)
add('drop M<-time (ramp), clock 1e8',lambda:mk(lambda t,s,d:d.at[M].add(-.2*jnp.clip(t-2,0,1)*s[M]),t0=1e8),[(M,3)],t0=1e8)
add('drop M<-time, clock 0',lambda:mk(lambda t,s,d:d.at[M].add(-.2*jnp.clip(t-2,0,1)*s[M])),[(M,3)])
add('drop S<-M, S fast 1e8',lambda:mk(lambda t,s,d:d.at[Sx].add(-1e8*(s[Sx]-s[M]))),[(Sx,M)],out=lambda p,s:s[Sx])
add('drop M<-S, S stiff big 1e6 near equilibrium',lambda:mk(lambda t,s,d:d.at[Sx].add(-1e6*(s[Sx]-1e6*s[X])).at[M].add(1e-7*s[Sx])),[(M,Sx)])
if __name__=='__main__':
    for n,f in D.items():
        try: f(n)
        except Exception as e: print(TREE,n,type(e).__name__,str(e)[:300],flush=True)
