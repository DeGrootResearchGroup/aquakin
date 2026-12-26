"""BSM2 with its shipped RejectStorage() (default: no release). steady_state volume (RIGHT 0.9*160=144 in a 160 m3 tank) and
steady_state_sensitivity of tank-5 SNH to muA, vs jax-free central FD of steady_state. FIX=1: release_held_states in the IFT."""
import sys,os,time; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.bsm import *
import aquakin.plant.bsm as B
a1=B.bsm2_asm1_model() if hasattr(B,"bsm2_asm1_model") else aquakin.load_model("asm1"); ad=aquakin.load_model("adm1")
if os.environ.get("FIX"):
    from aquakin.integrate.steady import release_held_states as R; o=jnp.linalg.solve
    def sv(J,b): 
        return o(J,b)
    import aquakin.plant.sensitivity as SM
    oj=jax.jacfwd
    class JX:
        def __getattr__(s,k): return getattr(jax,k)
        def jacfwd(s,f,**k):
            g=oj(f,**k)
            def h(x):
                J=g(x)
                if J.ndim==2 and J.shape[0]==J.shape[1]: J,_=R(J,f(x))
                return J
            return h
    SM.jax=JX()
p=build_bsm2(a1,ad,reject=RejectStorage()); p.add_influent("feed",bsm2_constant_influent(a1)); q=bsm2_parameters(a1,ad)
t=time.time(); s=p.steady_state(q,y0=jnp.asarray(bsm2_warm_start(p))); 
off=0; V=None
st=p._split_state(s.state)["reject_storage"]; print("converged",s.converged,"V storage",float(st[-1]),"RIGHT 144",round(time.time()-t),flush=True)
i5=p.states_by_unit; o=lambda y:p.states_by_unit(y)["tank5"][jnp.asarray([a1.species_index["SNH"]])]
k="asm1.muA" if "asm1.muA" in p.parameter_names() else [n for n in p.parameter_names() if n.endswith(".muA")][0]
print("GOT IFT",p.steady_state_sensitivity(q,output_fn=o,wrt=[k],state=s.state),flush=True)
ix=p.parameter_index(k); h=1e-3*float(q[ix]); A,Bb=[o(p.steady_state(q.at[ix].add(d),y0=s.state,tol=1e-8).state)[0] for d in(h,-h)]; print("RIGHT FD",(float(A)-float(Bb))/2/h)
