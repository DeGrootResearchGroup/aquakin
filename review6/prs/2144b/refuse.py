from common import *
from aquakin.plant import *
from aquakin.plant import Plant,PlantSensitivitySettings as PS
import aquakin.integrate.reused_jacobian as rj
HIT=[0]; o=rj.ReusedJacobianKvaerno3.step
def st(self,*a,**k): HIT[0]+=1; return o(self,*a,**k)
rj.ReusedJacobianKvaerno3.step=st
def t(n,f):
    HIT[0]=0
    try: r=f(); s="ran; reuse solver used" if HIT[0] else "ran; reuse solver NOT used"; 
    except Exception as e: s=f"{type(e).__name__}: {str(e)[:210]}"
    print(f"{n:52}",s,flush=True)
R=dict(reuse_jacobian=True)
t("persistent_newton",lambda:IntegratorConfig(persistent_newton=True,**R)); t("solver=",lambda:IntegratorConfig(solver=diffrax.Kvaerno5(),**R)); t("solver=Kvaerno3",lambda:IntegratorConfig(solver=diffrax.Kvaerno3(),**R)); t("order=5",lambda:IntegratorConfig(order=5,**R))
t("reuse_jacobian='yes'",lambda:IntegratorConfig(reuse_jacobian="yes")); t("replace order later",lambda:__import__("dataclasses").replace(IntegratorConfig(**R),order=5))
m=load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml'); c=SpatialConditions.uniform(1,T=293.15); p=m.default_parameters(); C=jnp.array([1.,.5]); S=lambda **k:SolverSettings(integrator=IntegratorConfig(**R),**k); K=list(m.parameters)[:1]
B=BatchReactor(m,c,settings=S()); T3=(0.,3.)
rs={"batch":(B,(C,T3)),"pfr":(PlugFlowReactor(m,c,n_points=5,length=2.,velocity=.5,settings=S()),(C,)),"dispersed":(DispersedFlowReactor(m,c,AxialGeometry(2.,6),.5,dispersion=.1,inlet={"A":1.},settings=S()),(C,T3)),"tanks in series":(TanksInSeries(m,c,3,2.,inlet={"A":1.},settings=S()),(C,T3)),
 "biofilm":(BiofilmReactor(m,c,n_layers=3,thickness=1e-3,area_per_volume=100.,diffusivity=1e-4,boundary_layer=1e-4,settings=S()),(jnp.broadcast_to(C,(4,2)),T3)),"track":(ParticleTrackReactor(m,Track(t=jnp.linspace(0,3,5),fields={"T":jnp.full(5,293.15)}),settings=S()),(C,))}
for n,(r,a) in rs.items():
    t(n+" solve",lambda:np.asarray(r.solve(*a,params=p).C))
    if hasattr(r,"solve_sensitivity"): t(n+" solve_sensitivity",lambda:r.solve_sensitivity(*a,params=p,sens_params=K))
    if hasattr(r,"steady_state") and n!="biofilm": t(n+" steady_state",lambda:r.steady_state(C,params=p))
    t(n+" grad",lambda:np.asarray(jax.grad(lambda q:jnp.sum(r.solve(*a,params=q).C))(p)))
t("CFDReactor step",lambda:CFDReactor(m,settings=S()))
t("low memory adjoint",lambda:jax.grad(lambda q:jnp.sum(BatchReactor(m,c,settings=S(diff=DifferentiationConfig(adjoint_low_memory=True))).solve(C,T3,params=q).C))(p))
t("low memory, plain solve",lambda:BatchReactor(m,c,settings=S(diff=DifferentiationConfig(adjoint_low_memory=True))).solve(C,T3,params=p))
t("forward-mode",lambda:jax.jacfwd(lambda q:jnp.sum(BatchReactor(m,c,settings=S(diff=DifferentiationConfig(mode='forward',method='through_solve'))).solve(C,T3,params=q).C))(p))
t("events",lambda:B.solve(C,T3,params=p,events=[Event(at_times=[1.],apply=lambda t,y,a:y+1.)]))
P=Plant("p",time_unit="s"); P.add_unit(CSTRUnit("t",model=m,volume=1.,input_port_names=["i"],conditions={"T":293.15})); P.add_influent("f",InfluentSeries.constant(m,{"A":1.},Q=1.),to="t.i"); q=P.default_parameters(); I=IntegratorConfig(**R); y=P.initial_state(); k=P.parameter_names()[:1]
t("plant solve",lambda:P.solve(T3,params=q,y0=y,integrator=I)); t("plant forward_fast",lambda:P.solve(T3,params=q,y0=y,integrator=I,forward_fast=True))
t("plant low memory adjoint",lambda:jax.grad(lambda z:jnp.sum(P.solve(T3,params=z,y0=y,integrator=I,diff=DifferentiationConfig(adjoint_low_memory=True)).state))(q))
t("plant balance",lambda:P.solve(T3,params=q,y0=y,integrator=I,balance=True))
for n,kw in(("solve_sensitivity settings integrator",dict(settings=I)),("solve_sensitivity integrator=",dict(integrator=I))): t("plant "+n,lambda:P.solve_sensitivity(q,k,t_span=T3,y0=y,**kw))
t("PS(reuse_jacobian)",lambda:PS(reuse_jacobian=True))
g=lambda s:s.state[-1]
for md in("forward","reverse"): t(f"plant dynamic_sensitivity {md} integrator=",lambda:P.dynamic_sensitivity(q,output_fn=g,t_span=T3,wrt=k,mode=md,y0=y,integrator=I)); t(f"plant dynamic_sensitivity {md} reuse_jacobian=",lambda:P.dynamic_sensitivity(q,output_fn=g,t_span=T3,wrt=k,mode=md,y0=y,reuse_jacobian=True))
for n in("steady_state","run_to_steady_state"):
    if hasattr(P,n): t("plant "+n,lambda:getattr(P,n)(params=q,y0=y,integrator=I))
ob=np.asarray(B.solve(C,T3,jnp.linspace(.5,3,5),params=p).C)[:,:1]
t("calibrate on reuse reactor",lambda:calibrate(B,C,ob,np.linspace(.5,3,5),K,observed_species=["A"]))
t("fisher on reuse reactor",lambda:fisher_information(B,params=p,C0=C,t_obs=np.linspace(.5,3,5),free_params=K,observed_species=["A"],sigma=.1))
