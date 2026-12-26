from common import *
src=open("sweep_plant.py").read(); exec(src[src.index("from aquakin.plant import"):src.index("yss=np")].replace("print(","(lambda *a,**k:None)("))
def chk(n,g,r): g=np.asarray(g);r=np.asarray(r); print(f"{n:50s}{np.abs(g-r).max()/np.abs(r).max():.1e}",flush=True)
from scipy.stats import qmc,norm
rg=np.array([[.15,.6],[.06,.2],[8.,25.]]); w=[KN[0],KN[1],RN]; N=32
of=lambda y: jnp.array([y[3]+.5*y[4],y[1]]); on=lambda Y: np.stack([Y[3]+.5*Y[4],Y[1]])
t=np.array([2.,10.]); od=lambda sol: jnp.array([sol.C_named("t2","B")[-1],jnp.mean(sol.C_named("t1","A"))]); y0=np.asarray(P.initial_state())
def full(z): return np.array([z[0],z[1],.2,z[2],1,1],dtype=complex)
fs=lambda z: on(ss(full(z))); 
def fd(z): Q=traj(full(z),y0,t); return np.array([Q[-1,4],Q[:,0].mean()])
for kind in("uniform","normal"):
    U=qmc.Sobol(d=3,scramble=True,rng=3).random_base2(5)
    if kind=="uniform": Z=rg[:,0]+(rg[:,1]-rg[:,0])*U; c=(rg[:,1]-rg[:,0])**2/np.pi**2; fac=np.ones_like(Z); inp=aquakin.InputDistribution()
    else:
        s=np.array([np.log(rg[0,1]/rg[0,0])/4,(rg[1,1]-rg[1,0])/4,np.log(rg[2,1]/rg[2,0])/4]); mu=np.array([np.log(.3),.12,np.log(QR)]); X=mu+s*norm.ppf(U); Z=np.c_[np.exp(X[:,0]),X[:,1],np.exp(X[:,2])]; c=s**2; fac=np.c_[Z[:,0],np.ones(N),Z[:,2]]; inp=aquakin.InputDistribution("normal",transforms=["positive_log","none","positive_log"])
    def ref(f):
        J=np.array([jac(f,z) for z in Z])*fac[:,None,:]; V=np.array([f(z.astype(complex)).real for z in Z]).var(0); return (J**2).mean(0)*c/V[:,None]
    chk("steady_state_dgsm "+kind,P.steady_state_dgsm(rg,output_fn=of,wrt=w,n_samples=N,seed=3,inputs=inp).sobol_total_bound,ref(fs))
    for md in("reverse","forward"): chk(f"dynamic_dgsm {kind} {md}",P.dynamic_dgsm(rg,output_fn=od,wrt=w,t_span=(0.,10.),t_eval=jnp.asarray(t),n_samples=N,seed=3,inputs=inp,mode=md).sobol_total_bound,ref(fd))
