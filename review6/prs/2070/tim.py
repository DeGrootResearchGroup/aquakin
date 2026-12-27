"""CPU and wall seconds of repeated solves (compiled), min of k; first-call time; peak memory. usage: tim.py cases"""
import sys,time,resource,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2123")
import aquakin,jax,jax.numpy as jnp,numpy as np; from aquakin import *
import battery as Q
print(aquakin.__file__.split("/")[-3]); I=IntegratorConfig; a=Q.a; U=SpatialConditions.uniform(1,T=293.15)
def tm(l,f,k=5):
    t=time.time(); x=np.asarray(f()); first=time.time()-t; W=[];C=[]
    for _ in range(k): t,c=time.perf_counter(),time.process_time(); np.asarray(f()); W.append(time.perf_counter()-t); C.append(time.process_time()-c)
    print(f"{l:34s} first {first:6.1f} wall min {min(W):.4f} med {np.median(W):.4f} cpu min {min(C):.4f}  sum {np.abs(x).sum():.12g}  peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB",flush=True)
s=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/ez/tests/fixtures/simple_model.yaml')
for c in sys.argv[1].split(","):
    if c in ("tanks","tanks300"):
        for N in ((30,100) if c=="tanks" else (300,)):
            r=TanksInSeries(s,U,N,20.); tm(f"tanks simple {N}",lambda:r.solve(jnp.array([0.,0.]),(0,40.),jnp.linspace(1,40,9),inlet={"A":"1+0.3*sin(t)"}).C)
        if c=="tanks300": continue
        y=a.concentrations(Q.F0)
        for N in (15,40):
            r=TanksInSeries(a,a.default_conditions(),N,.5); tm(f"tanks asm1 {N}",lambda:r.solve(y,(0,1.),jnp.linspace(.1,1,5),inlet={k:v for k,v in Q.F0.items()}).C,4)
        if 1: pass
    if c=="tgrad":
        r=TanksInSeries(s,U,100,20.); tm("tanks simple 100 grad",lambda:jax.grad(lambda k:r.solve(jnp.array([0.,0.]),(0,40.),jnp.array([40.]),params=jnp.array([k]),inlet={"A":1.}).C[-1,1])(.1),4)
    if c=="disp":
        for N in (40,200):
            r=DispersedFlowReactor(s,U,AxialGeometry(length=30.,n_cells=N),velocity=.5,dispersion_number=.05); tm(f"dispersed {N}",lambda:r.solve(jnp.array([0.,0.]),(0,90.),jnp.linspace(1,90,9),inlet={"A":1.}).C)
    if c=="bsm1":
        from aquakin.plant.bsm import build_bsm1,bsm1_warm_start; from aquakin.plant.influent import load_bsm1_influent
        for tak in (False,True):
            p=build_bsm1(a,use_takacs=tak); p.add_influent("feed",load_bsm1_influent("dry",a)); y0=bsm1_warm_start(p,a); v=p.default_parameters()
            tm(f"bsm1 takacs={tak} 2 d",lambda:p.solve((0,2.),jnp.array([1.,2.]),params=v,y0=y0,rtol=1e-5).state); tm(f"bsm1 takacs={tak} fast",lambda:p.solve((0,2.),jnp.array([1.,2.]),params=v,y0=y0,rtol=1e-5,forward_fast=True).state)
            g=jax.jit(jax.grad(lambda q:p.solve((0,1.),jnp.array([1.]),params=q,y0=y0,rtol=1e-5).state[-1,:30].sum())); tm(f"bsm1 takacs={tak} grad 1 d",lambda:g(v),4)
        p=build_bsm1(a,use_takacs=False); p.add_influent("feed",load_bsm1_influent("dry",a)); vs=jnp.stack([v*s for s in (.95,1.,1.05,1.1)]) if len(v)==len(p.default_parameters()) else jnp.stack([p.default_parameters()*s for s in (.99,1.,1.01,1.02)]); y0=bsm1_warm_start(p,a)
        h=jax.jit(jax.vmap(lambda q:p.solve((0,1.),jnp.array([1.]),params=q,y0=y0,rtol=1e-5).state)); tm("bsm1 vmap of 4, 1 d",lambda:h(vs),4)
    if c=="batch":
        r=BatchReactor(a,a.default_conditions()); y=a.concentrations({"SO":2.,"SNH":20.,"SS":60.,"XB_H":2000.,"XB_A":100.,"XS":100.,"SALK":7.}); tm("batch asm1",lambda:r.solve(y,(0,.5),jnp.linspace(.1,.5,5)).C,20)
        r2=BatchReactor(a,a.default_conditions()); y2=y.at[a.species_index["XB_A"]].set(0.); tm("batch asm1 no XB_A",lambda:r2.solve(y2,(0,.5),jnp.linspace(.1,.5,5)).C,20)
        V=jnp.stack([y*s for s in np.linspace(.8,1.2,16)]); f=jax.jit(jax.vmap(lambda q:r.solve(q,(0,.5),jnp.array([.5])).C)); tm("batch asm1 vmap 16",lambda:f(V),8)
    if c=="bsm2":
        from aquakin.plant.bsm import bsm2_asm1_model,bsm2_constant_influent,bsm2_parameters,bsm2_warm_start,build_bsm2
        m2=bsm2_asm1_model(); ad=aquakin.load_model("adm1"); pb=build_bsm2(m2,ad); pb.add_influent("feed",bsm2_constant_influent(m2)); pp=jnp.asarray(bsm2_parameters(m2,ad)); yb=jnp.asarray(bsm2_warm_start(pb))
        tm("bsm2 2 d",lambda:pb.solve((0,2.),jnp.array([1.,2.]),params=pp,y0=yb*1.05,rtol=1e-5).state); tm("bsm2 fast",lambda:pb.solve((0,2.),jnp.array([1.,2.]),params=pp,y0=yb*1.05,rtol=1e-5,forward_fast=True).state)
