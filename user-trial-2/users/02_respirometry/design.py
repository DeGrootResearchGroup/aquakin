from common import *
import jax
# theta: muH KS Y X0 S0_old, dose factor of new flask
nm=["muH","KS","Y_H","X0","S0_old","dosef"]; th=jnp.array([4.4,21.,.67,302.,119.4,1.])
p0=P(kh=0.); ix=jnp.array([m.param_index[n] for n in nm[:3]]); L=["positive_log"]*2+["logit"]+["positive_log"]*3
sp=m.species_index
def curve(p,S,X,te):
    c=C0(1.,1.).at[sp["SS"]].set(S).at[sp["XB_H"]].set(X).at[sp["SNH"]].set(80.)
    s=r.solve(c,(0.,float(te[-1])),te,params=p,time_unit="min"); return jax.vmap(lambda c:our_fn(c,p))(s.C)
def F(fn,sig): return np.asarray(aquakin.fisher_information_from_fn(fn,th,names=nm,sigma=sig,transforms=L,mode="reverse").matrix)
told=np.asarray(t); up=lambda v:p0.at[ix].set(v[:3])
base=F(lambda v:curve(up(v),v[4],v[3],told),.6)
pri=lambda x=.15,d=.02:np.diag([0,0,0,1/x**2,0,1/d**2])
def sd(M): return np.sqrt(np.diag(np.linalg.inv(M)))*np.array([4.4,21,.67*.33,302,119.4,1])
def show(n,M): print(f"{n:34s}"," ".join(f"{a}={b:.3g}" for a,b in zip(nm,sd(M))),flush=True)
show("this test, X0+-15%",base+pri())
know=base.copy();know=know+pri();know[4,4]+=1/.03**2;show("this test, S0 known to 3%",know)
know2=know.copy();know2[3,3]-=1/.15**2;know2[3,3]+=1e-6;show("  same, X0 unknown",know2)
for D,xf in((20,1),(60,1),(120,1),(240,1),(400,1),(60,.25),(120,.25),(240,.25),(30,.1)):
    # depletion time by simulation
    tt=np.linspace(0,1440,481);c=np.asarray(curve(up(th),D,302*xf,tt)); T=float(tt[np.argmax(c<.02*c.max())])*1.15 if (c<.02*c.max()).any() else 1440.
    te=np.linspace(0,T,41); f=F(lambda v:curve(up(v),D*v[5],v[3]*xf,te),.6)
    show(f"dose {D} X*{xf} T={T:.0f}min peak {c.max():.0f}",f+base+pri()); 
    if D in(60,120,240) : show("     alone, X0 unknown",f+pri(x=1e3)+np.diag([0,0,0,0,1,0]))
print("--- combined and sampling")
def cand(D,xf,te): return F(lambda v:curve(up(v),D*v[5],v[3]*xf,te),.6)
B=base+pri()
show("240 to 300 min every 3",B+cand(240,1,np.arange(0,301,3.)))
show("20 every 2 to 80",B+cand(20,1,np.arange(0,81,2.)))
show("both",B+cand(240,1,np.arange(0,301,3.))+cand(20,1,np.arange(0,81,2.)))
show("both, X0 unknown",B-np.diag([0,0,0,1/.15**2,0,0])+cand(240,1,np.arange(0,301,3.))+cand(20,1,np.arange(0,81,2.)))
for a,b_ in((0,60),(0,150),(0,210),(150,300),(200,260)): 
    te=np.arange(0,301,3.);sig=jnp.where((te>=a)&(te<=b_),.6,jnp.inf)
    show(f"240, only {a}-{b_}",B+F(lambda v:curve(up(v),240*v[5],v[3],te),sig))
te=np.arange(0,301,30.);print(te,np.asarray(curve(up(th),240,302,te)).round(1))
