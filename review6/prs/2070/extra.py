if "more" in G:
    import battery as Q; from aquakin.plant import *
    for mn in ("adm1",):
        mm=aquakin.load_model(mn); r=BatchReactor(mm,mm.default_conditions()); rec(mn+" batch",lambda:r.solve(mm.default_concentrations(),(0,5.),jnp.linspace(0,5,6)).C)
    for mn in [q for q in ("asm2d","asm3","ozone_bromate","uv_h2o2","chlorine_decay") if q in aquakin.list_models()] if hasattr(aquakin,"list_models") else []:
        mm=aquakin.load_model(mn); r=BatchReactor(mm,mm.default_conditions()); rec(mn+" batch",lambda:r.solve(mm.default_concentrations(),(0,1.),jnp.linspace(0,1,6)).C)
    sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/prs/lfg_grad")
    def mkp(kind):
        p=Q.line(Q.ser([0,.2,.3,60],Q=[1000,1000,2000,2000]),n=3); a=Q.a; kw=dict(volume=1000.,input_port_names=None)
        if kind=="storage": u=StorageTank("u",a,volume=1000.,output_flow=100.)
        elif kind=="ifas": u=IFASUnit("u",a,volume=1000.,conditions={"T":293.15},specific_surface_area=500.,fill_fraction=.5,biofilm_thickness=1e-4)
        elif kind=="takacs": u=TakacsClarifier("u",a,area=300.,height=4.,underflow_Q=100.)
        p.add_unit(u); p.connect("sp.out",f"u.{u.input_ports[0]}"); return p
    for k in ("storage","ifas","takacs"):
        try: p=mkp(k); plant_group(k,p,.6,None,p.default_parameters(),("auto",),True,False); rec(k+" steady",lambda:p.run_to_steady_state().state)
        except Exception as e: print(k,type(e).__name__,str(e)[:200])
if "bsm2" in G:
    from aquakin.plant.bsm import bsm2_asm1_model,bsm2_constant_influent,bsm2_parameters,bsm2_warm_start,build_bsm2
    m2=bsm2_asm1_model(); ad=aquakin.load_model("adm1"); p=build_bsm2(m2,ad); p.add_influent("feed",bsm2_constant_influent(m2)); pp=jnp.asarray(bsm2_parameters(m2,ad)); y0=jnp.asarray(bsm2_warm_start(p)); te=jnp.linspace(0,2.,5)
    rec("bsm2 solve",lambda:p.solve((0,2.),te,params=pp*1.0,y0=y0*1.05).state); rec("bsm2 fast",lambda:p.solve((0,2.),te,params=pp,y0=y0*1.05,forward_fast=True).state)
    for ff in (False,True):
        t=time.time(); [np.asarray(p.solve((0,2.),te,params=pp,y0=y0*1.05,forward_fast=ff).state) for _ in range(3)]; print("   bsm2 repeated fast=%s"%ff,round((time.time()-t)/3,3),"s",flush=True)
    rec("bsm2 steady",lambda:p.steady_state(params=pp,y0=y0).state)
if "a2o" in G:
    import inspect; from aquakin.plant import a2o; print([n for n in dir(a2o) if "build" in n])
