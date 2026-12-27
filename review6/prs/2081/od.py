"""optimize_design on hard cases with known answers, one line each."""
import warnings; warnings.simplefilter("ignore")
import os,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin import optimize_design as OD
from aquakin.integrate.design import Constraint as K
print(aquakin.__file__)
def t(l,right,f,cons=False):
    try: r=f(); print(f"{l:62s} x {np.array2string(r.x,precision=5)} obj {r.objective:.6g} feas {r.feasible} ok {r.success} | RIGHT {right}{'' if r.success else ' '+r.message[:40]}",flush=True)
    except Exception as e: print(f"{l:62s} {type(e).__name__}: {str(e)[:130]} | RIGHT {right}",flush=True)
q=lambda x:(x[0]-.3)**2+(x[1]-.7)**2; B=[(0.,1.)]*2
for s in (1e-12,1e-7,1.,1e12): t(f"quadratic x{s:g}","[.3 .7]",lambda:OD(lambda x:s*q(x),B)); 
t("maximize, -quadratic x1e-12","[.3 .7]",lambda:OD(lambda x:-1e-12*q(x),B,maximize=True)); t("quadratic + 1e6","[.3 .7]",lambda:OD(lambda x:q(x)+1e6,B)); t("quadratic x1e-9 + 1","[.3 .7]",lambda:OD(lambda x:1e-9*q(x)+1.,B))
t("maximum at the centre start (minimize)","a corner, -.5",lambda:OD(lambda x:-(x[0]-.5)**2-(x[1]-.5)**2,B)); t("nearly stationary centre: cos, off by 1e-9","x=0 or 1, -1",lambda:OD(lambda x:jnp.cos(2*jnp.pi*(x[0]-1e-9)),[(0.,1.)]))
for e in (1e-3,1e-6,1e-9,1e-12): t(f"start slope {e:g}: quartic valley from its hilltop","x=0 or 1",lambda:OD(lambda x:-(x[0]-.5+e)**2,[(0.,1.)]))
t("double well, start near the hilltop 1e-8","0.2 or .8, 0",lambda:OD(lambda x:((x[0]-.2)*(x[0]-.8-1e-8))**2,[(0.,1.)])); t("flat","any",lambda:OD(lambda x:0.*x[0]+3.,[(0.,1.)])); t("all zero, constraint x>=.7","x>=.7",lambda:OD(lambda x:0.*x[0],[(0.,1.)],constraints=[K(lambda x:x[0],lower=.7)]))
for n in (1,4,8,16,64): t(f"1/x + 100x^2 on [1e-6,1], {n} starts",".17100, 8.7721",lambda:OD(lambda x:1/x[0]+100*x[0]**2,[(1e-6,1.)],n_starts=n))
for n in (1,8,32): t(f"exp wall exp(40x) + 1e3(y-.3)^2, {n} starts","[0 .3] 1",lambda:OD(lambda x:jnp.exp(40*x[0])+1e3*(x[1]-.3)**2,B,n_starts=n))
for n in (1,8,32): t(f"steep wall exp(60(x-.5))+(x-.3)^2+(y-.7)^2, {n} starts","[.3 .7] 6e-6",lambda:OD(lambda x:jnp.exp(60*(x[0]-.5))+q(x),B,n_starts=n))
for n in (1,8): t(f"-log(x) + 20x on [1e-9,1], {n} starts",".05 3.9957",lambda:OD(lambda x:-jnp.log(x[0])+20*x[0],[(1e-9,1.)],n_starts=n))
for n in (1,4,8): t(f"nan below .3, {n} starts",".6",lambda:OD(lambda x:jnp.where(x[0]<.3,jnp.nan,(x[0]-.6)**2),[(0.,1.)],n_starts=n)); t(f"sqrt slope inf at a start x0=0, {n}",".25 -.25",lambda:OD(lambda x:x[0]-jnp.sqrt(x[0]),[(0.,1.)],x0=[0.] if n==1 else None,n_starts=n))
t("nan at the only start, x0","-",lambda:OD(lambda x:jnp.where(x[0]<.3,jnp.nan,(x[0]-.6)**2),[(0.,1.)],x0=[.1]))
t("infinite upper bound","3",lambda:OD(lambda x:(x[0]-3.)**2,[(0.,np.inf)],x0=[1.])); t("both infinite","3",lambda:OD(lambda x:(x[0]-3.)**2,[(-np.inf,np.inf)],x0=[1.])); t("bounds 0..1e30","3",lambda:OD(lambda x:(x[0]-3.)**2,[(0.,1e30)],x0=[1.])); t("bounds 0..1e6, optimum 3, x0 1","3",lambda:OD(lambda x:(x[0]-3.)**2,[(0.,1e6)],x0=[1.]))
t("lower == upper","[.5 .7]",lambda:OD(q,[(.5,.5),(0.,1.)])); t("all fixed","[.5 .5]",lambda:OD(q,[(.5,.5),(.5,.5)])); t("x0 outside the box","[.3 .7]",lambda:OD(q,B,x0=[2.,-1.])); t("one variable",".3",lambda:OD(lambda x:(x[0]-.3)**2,[(0.,1.)]))
print("--- limits")
cost=lambda x:x[0]+2*x[1]
for s in (1e-12,1e-7,1.,1e9): t(f"cost, s*exp(-3x-5y)<=.1s, s={s:g}","[.7675 0] .7675",lambda:OD(cost,B,constraints=[K(lambda x:s*jnp.exp(-3*x[0]-5*x[1]),upper=.1*s)]) )
for L in (1e-2,1e-4,1e-6,1e-9,1e-14): t(f"limit {L:g} on exp(-20x), min x",f"{-np.log(L)/20:.6f}",lambda:OD(lambda x:x[0],[(0.,2.)],constraints=[K(lambda x:jnp.exp(-20*x[0]),upper=L)]))
for L in (1e-3,1e-6,1e-9): t(f"x*y <= {L:g}, max x+y","1+L",lambda:OD(lambda x:x[0]+x[1],B,maximize=True,constraints=[K(lambda x:x[0]*x[1],upper=L)]))
for L in (1e-3,1e-6,1e-9): t(f"linear 1000x-300 <= {L:g}, max x",f"{.3+L/1000:.6f}",lambda:OD(lambda x:x[0],[(0.,1.)],maximize=True,constraints=[K(lambda x:1000*x[0]-300,upper=L)]))
t("limit 0: x-.3 <= 0, max x",".3",lambda:OD(lambda x:x[0],[(0.,1.)],maximize=True,constraints=[K(lambda x:x[0]-.3,upper=0.)])); t("limit 0, 1e-9 size","0.3",lambda:OD(lambda x:x[0],[(0.,1.)],maximize=True,constraints=[K(lambda x:1e-9*(x[0]-.3),upper=0.)]))
t("limit 0 that cannot be met: x+1e-3<=0","feas False",lambda:OD(lambda x:x[0],[(0.,1.)],constraints=[K(lambda x:x[0]+1e-3,upper=0.)])); t("limit 0, 1e-9(x+1e-3)","feas False",lambda:OD(lambda x:x[0],[(0.,1.)],constraints=[K(lambda x:1e-9*(x[0]+1e-3),upper=0.)])); t("limit 0, flat at the start (x-.5)^2+1e-3<=0","feas False",lambda:OD(lambda x:x[0],[(0.,1.)],constraints=[K(lambda x:(x[0]-.5)**2+1e-3,upper=0.)]))
t("limit 0, steep far away: exp(30x)-1e4<=0, max x","0.30701",lambda:OD(lambda x:x[0],[(0.,1.)],maximize=True,constraints=[K(lambda x:jnp.exp(30*x[0])-1e4,upper=0.)])); t("same, 16 starts","0.30701",lambda:OD(lambda x:x[0],[(0.,1.)],maximize=True,n_starts=16,constraints=[K(lambda x:jnp.exp(30*x[0])-1e4,upper=0.)])); t("limit 0 violated by .5 where slope 1e13: exp(30x)+.5<=... ","feas False",lambda:OD(lambda x:x[0],[(0.,1.)],n_starts=16,constraints=[K(lambda x:jnp.exp(30*x[0])+.5,upper=0.)]))
t("upper -2 on -5x, min x",".4",lambda:OD(lambda x:x[0],[(0.,1.)],constraints=[K(lambda x:-5*x[0],upper=-2.)])); t("lower -1e-7 on -1e-6x, max x",".1",lambda:OD(lambda x:x[0],[(0.,1.)],maximize=True,constraints=[K(lambda x:-1e-6*x[0],lower=-1e-7)]))
t("infeasible 1e-7","feas False",lambda:OD(lambda x:x[0],[(0.,1.)],constraints=[K(lambda x:1e-6*(1+x[0]),upper=1e-7)])); t("lower=upper=.4","0.4",lambda:OD(lambda x:-x[0],[(0.,1.)],constraints=[K(lambda x:x[0],lower=.4,upper=.4)])); t("temperature 293.15 +- .01 about 293","0.6",lambda:OD(lambda x:-x[0],[(0.,1.)],constraints=[K(lambda x:293.+.25*x[0],upper=293.15)]))
t("20 constraints","[.6 .4]",lambda:OD(lambda x:-x[0]-x[1],B,constraints=[K(lambda x,k=k:(1+k)*(x[0]+x[1]),upper=1.*(1+k)) for k in range(18)]+[K(lambda x:x[0],lower=.6),K(lambda x:x[1],lower=.4)])); t("log constraint, limit 1e6 (10 % slack?)",".5",lambda:OD(lambda x:-x[0],[(0.,1.)],constraints=[K(lambda x:2e6*x[0],upper=1e6)]))
for m in ("trust-constr","COBYLA","COBYQA"): t("method "+m,"[.7675 0]",lambda:OD(cost,B,method=m,constraints=[K(lambda x:jnp.exp(-3*x[0]-5*x[1]),upper=.1)]))
