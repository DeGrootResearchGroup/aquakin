"""BSM1: does the backward's coloured Jacobian equal jacfwd along the trajectory, for the shipped files and for a constant feed followed
by them? Equality at every time means equal gradients. RIGHT is jacfwd of the same augmented right-hand side. With 'grad' also the gradient of
tank-5 SNH at the end, coloured against dense. usage: c3 feed [grad]; feed = dry rain storm delay_dry const flowstep waste_step"""
import sys, warnings, time, aquakin, jax, numpy as np, jax.numpy as jnp
from aquakin import IntegratorConfig
from aquakin.plant import InfluentSeries
from aquakin.plant.influent import load_bsm1_influent
from aquakin.plant.bsm import build_bsm1
from aquakin.integrate.colored_jacobian import materialize_colored_jacobian
from aquakin.integrate.seam import _autonomize
import os
if os.environ.get("FIX"): # the proposed cure: the time column of the pattern filled
    import aquakin.plant.colored as pc; o=pc.ColoredJacobianManager._build_and_guard
    def new(self,*q,extra_pattern,context,**k):
        if "stable_adjoint" in context: extra_pattern=extra_pattern.copy(); extra_pattern[:-1,-1]=True
        return o(self,*q,extra_pattern=extra_pattern,context=context,**k)
    pc.ColoredJacobianManager._build_and_guard=new
a=aquakin.load_model("asm1"); feed=sys.argv[1]; D0=15.
def series(kind):
    if kind in("dry","rain","storm"): return load_bsm1_influent(kind,a)
    s=load_bsm1_influent("dry",a); Q=np.asarray(s.Q); C=np.asarray(s.C); t=np.asarray(s.t)
    m=np.average(C,axis=0,weights=Q); q=Q.mean()
    if kind=="delay_dry": return InfluentSeries(t=np.r_[0,D0-1/96,t+D0],Q=np.r_[q,q,Q],C=np.vstack([m,m,C]),model=a)
    if kind=="const": return InfluentSeries(t=np.array([0,60.]),Q=np.array([q,q]),C=np.vstack([m,m]),model=a)
    if kind=="flowstep": return InfluentSeries(t=np.array([0,D0,D0+.1,60.]),Q=np.array([q,q,1.4*q,1.4*q]),C=np.vstack([m]*4),model=a)
def build():
    p=build_bsm1(a) if feed!="waste_step" else build_bsm1(a,wastage_flow="385 + 150*step(t-15)")
    p.add_influent("feed",series("const" if feed=="waste_step" else feed),to=getattr(p,"influent_endpoint",None)); return p
if __name__=="__main__":
    p=build(); v0=p.default_parameters(); y0=p.initial_state(); n=y0.size
    T={"dry":1.,"rain":10.,"storm":11.,"delay_dry":D0+1,"flowstep":D0+1,"const":1.,"waste_step":D0+1}[feed]
    te=np.unique(np.r_[np.linspace(0,T,30),np.linspace(max(0,T-1),T,20)+1e-3*0]); z=p.solve(t_span=(0,T),t_eval=te,rtol=1e-6)
    p._colored.adjoint_jacobian_builder(0.,1e-6,1e-6); rf=p._colored._adjoint_builder[4]
    pat=np.asarray(rf.pattern)!=0; col=np.asarray(rf.color_of); print(feed,"states",n,"colours",col.max()+1,"time col entries",int(pat[:-1,-1].sum()),"shares",int((col==col[-1]).sum()-1))
    f,_=p._recycle.cached_rhs(jnp.asarray(0.),p._split_state(y0),v0); F,_=_autonomize(f,y0,0.); g=lambda x:F(0.,x,v0)
    cmp=jax.jit(lambda x:(jax.jacfwd(g)(x),materialize_colored_jacobian(rf,g,x))); bad=[]
    for i,t in enumerate(te):
        J,K=map(np.asarray,cmp(jnp.concatenate([z.state[i],jnp.asarray([t])]))); D=np.abs(J-K)[:-1,:-1]; r=D/np.maximum(np.abs(J[:-1,:-1]).max(1,keepdims=True),1e-300)
        if r.max()>1e-7: bad.append((round(float(t),2),int((r>1e-7).sum()),float("%.2g"%r.max())))
    print(" times with a wrong df/dy:",len(bad),"of",len(te),bad[:8],flush=True)
    if len(sys.argv)>2:
        def L(v,c="auto"):
            s=p.solve(t_span=(0,T),t_eval=jnp.asarray([T]),params=v,integrator=IntegratorConfig(colored_jacobian=c)); return p._split_state(s.state[-1])["tank5"][a.species_index["SNH"]]
        nm=p.parameter_names(); ix=[p.parameter_index("asm1."+k) for k in("muA","muH","bH","kh","KNH_A")]
        for c in (("auto","auto") if os.environ.get("FIX") else ("auto",False) if feed!="dry" else ("auto","auto")):
            s=time.time(); G=np.asarray(jax.grad(L)(v0,c)); print(" grad" ,c,G[ix],"%.0f s"%(time.time()-s),flush=True)
