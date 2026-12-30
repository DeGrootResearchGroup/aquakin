"""A substrate taken up at V*A/(Ks+A) (tiny Ks) while its supply p0 + s*max(t-t1,0) rises past V. Rates clipped at 0.
RIGHT (Ks -> 0): A = 0 until t* = t1+(V-p0)/s, then s/2 (t-t*)^2; P = A0 + integral of supply - A."""
from common import *
src=open("sw2.py").read(); exec(src[src.index("Y='''"):src.index("F={")]); open("sq.yaml","w").write(Y%"p0 + s*max([C]-t1, 0.0)"); m=load_model_from_file("sq.yaml"); nm=[x.split(".")[-1] for x in m.parameters]
def run(Ks,t1,s,V,rt,at,reuse,te,A0=None,**k):
    A0=.5*V if A0 is None else A0
    v=dict(p0=1.,s=s,t1=t1,w=1.,V=V,Ks=Ks,one=1.); p=jnp.asarray([v[x] for x in nm])
    R=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at,integrator=IC(reuse,max_steps=20000,**k)))
    y=go(lambda:R.solve(jnp.array([A0,0.,0.]),(0.,te[-1]),jnp.asarray(te),params=p).C); ts=t1+(V-1)/s
    A=np.where(te>ts,s/2*(te-ts)**2,0.)+0*te; A=np.where(te<A0/(V-1),A0-(V-1)*te,A); S=te+s/2*np.maximum(te-t1,0)**2; return y,np.stack([A,A0+S-A,te],1),np.asarray(R.atol)
if __name__=="__main__":
    te=np.sort(np.concatenate([[25.],np.linspace(45,100,30)])); bad={False:0,True:0}; N=0; W=[]
    for lk in np.arange(-18,-7,.5):
      for t1,s,V in((50.,.5,2.),(50.,.1,2.),(20.,3.,5.)):
        for rt,at in((1e-4,None),(1e-6,None),(1e-4,1e-3)):
            N+=1; row=[]
            for r in(False,True):
                y,R,a=run(10**lk,t1,s,V,rt,at,r,te); a=np.maximum(a,3*10**lk)
                e=np.inf if y[0] is None else err(y[0],R,rt,a).max(); row.append((e,y[1]))
                if e>10: bad[r]+=1
            if max(row[0][0],row[1][0])>10: print(f"Ks=1e{lk} t1={t1} s={s} V={V} rtol {rt:g} atol {at}: def {row[0]} reuse {row[1]}",flush=True)
    print("more than 10 tolerances off: default",bad[False],"reuse",bad[True],"of",N)
    y,R,a=run(1e-13,50.,.5,2.,1e-4,None,True,te); print("atol",a); print("   t     A got     A right     P got    P right")
    for t,g,w in zip(te,y[0],R): print(f"{t:7.2f} {g[0]:12.5g} {w[0]:12.5g} {g[1]:12.7g} {w[1]:12.7g}")
