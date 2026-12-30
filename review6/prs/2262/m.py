# the reactors that use the same search: a dispersed-flow tank and a biofilm, several starts, against a long solve
import warnings,sys; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,time
from aquakin.integrate.dispersed_flow import *
import aquakin.integrate.dispersed_flow as df
asm=aquakin.load_model("asm1"); two=aquakin.load_model("asmn_n2o"); C=aquakin.SpatialConditions.uniform(T=293.15); R=np.random.default_rng(3)
def rep(tag,go,truth):
  t=time.time()
  try: s=go()
  except Exception as e: print(f"{tag:40s} RAISES {type(e).__name__} {str(e)[:120]}",flush=True); return
  dt=time.time()-t; a=np.asarray(s.profile if hasattr(s,"profile") else s.C)[-1]; 
  if truth is None: d=None
  else: d=float(np.max(np.abs(a-truth)/(np.abs(truth)+1e-3*np.abs(truth).max())))
  print(f"{tag:40s} conv {bool(s.converged)} its {int(s.iterations)} res {float(s.residual):.1e} {dt:.1f}s off from time {d if d is None else round(d,5)}",flush=True); return a
for name,m,o2 in (("asm1",asm,"SO"),):
  inl=m.concentrations({"SI":30.,"SS":60.,"XS":50.,"XB_H":200.,"XB_A":15.,"SNH":25.,"SO":8.,"SALK":7.,"XI":50.}); 
  for d,L in ((.1,.05),(1.,.05),(10.,1.)):
    r=df.DispersedFlowReactor(m,C,df.AxialGeometry(L*10,20),5.,dispersion_number=d)
    e=np.asarray(r.solve(inl,(0.,60.),inlet=inl).profile)[-1] if L<1 else np.asarray(r.solve(inl,(0.,200.),inlet=inl).profile)[-1]
    rep(f"dispersed {name} d={d}",lambda:r.steady_state(inl),e)
    for s in range(3):
      g=np.asarray(inl)*R.uniform(0,3,(20,m.n_species)); rep(f"   start moved {s}",lambda:r.steady_state(inl,guess=g),e)
# washout-prone: no biomass in the inlet, strong dispersion, a seeded start
inl0=asm.concentrations({"SS":200.,"SNH":25.,"SO":300.,"SALK":7.,"XB_H":0.,"XB_A":0.})
r=df.DispersedFlowReactor(asm,C,df.AxialGeometry(10.,20),5.,dispersion_number=5.)
for b in (1.,10.,100.):
  g=np.array(inl0); g[asm.species_index["XB_H"]]=b; g[asm.species_index["XB_A"]]=b/10; e=np.asarray(r.solve(g,(0.,300.),inlet=inl0).profile)[-1]; a=rep(f"no biomass in feed, start XB_H {b:g}",lambda:r.steady_state(inl0,guess=g),e); print("       XB_H outlet found/in time",None if a is None else a[-1,asm.species_index["XB_H"]],e[-1,asm.species_index["XB_H"]],"XB_A",None if a is None else a[-1,asm.species_index["XB_A"]],e[-1,asm.species_index["XB_A"]])
# biofilm, continuous feed
S0=asm.concentrations({"SI":30.,"SS":60.,"XS":20.,"XB_H":3000.,"XB_A":300.,"SNH":25.,"SO":6.,"SALK":7.,"XI":500.}); fe=asm.concentrations({"SI":30.,"SS":60.,"XS":20.,"XB_H":10.,"XB_A":1.,"SNH":25.,"SO":60.,"SALK":7.})
for nl,A,dil in ((4,200.,2.),(8,500.,10.),(8,100.,.5)):
  sol=np.array([not n.startswith("X") for n in asm.species])
  try: b=aquakin.BiofilmReactor(asm,C,n_layers=nl,thickness=5e-4,area_per_volume=A,diffusivity=1e-4,boundary_layer=1e-4,feed=fe,dilution_rate=dil,soluble_mask=sol,max_density=3e4 if nl==8 else None,k_det=.1)
  except Exception as e: print("biofilm",type(e).__name__,str(e)[:200]); continue
  p=asm.default_parameters()
  y=np.asarray(S0)
  for tag,y,w in (("own",y,.1),("no warmup",y,0.),("x3",3*y,0.),("/10",y/10,0.)):
    try: e=b.solve(jnp.asarray(y),params=p,t_span=(0.,1000.)); e=np.asarray(e.profile if hasattr(e,"profile") else e.C)[-1]
    except Exception as x: print("time solve",type(x).__name__,str(x)[:120]); e=None
    rep(f"biofilm layers {nl} D {dil:g} start {tag}",lambda:b.steady_state(jnp.asarray(y),p,warmup=w),e)
