"""Every setting of every unit edited in place, against a unit built that way: RIGHT = a fresh unit with the setting."""
from common import *
m=tiny(k=2.0,kh=0.5)
C=jnp.array([100.,5.,2500.,300.,20.])
T={"T":293.15}
def cmp(make,edits,ports=("inlet",),t=0.1):
    for name,(edit,kw) in edits.items():
        ps=[]
        for mode in("edit","fresh","orig"):
            u=make(**(kw if mode=="fresh" else {}))
            p=Plant("p",time_unit="d"); p.add_unit(u); port=u.input_ports[0]
            p.add_influent("in",InfluentSeries.constant(m,{"A":100.,"X":2500.,"XI":300.,"SI":20.},Q=1000.),to=f"{u.name}.{port}")
            s=p.solve((0.,.05),t_eval=jnp.linspace(0,.05,3))
            if mode=="edit":
                edit(u); 
            try:
                y0=None
                s=p.solve((0.,.2),t_eval=jnp.linspace(0,.2,5))
                ou=[p.stream(s,f"{u.name}.{q}") for q in u.output_ports]
                ps.append(np.concatenate([np.asarray(s.state)[-1]]+[np.concatenate([np.asarray(o.Q)[-1:],np.asarray(o.C)[-1]]) for o in ou]))
            except Exception as e: ps.append(repr(e)[:150])
        a,b,o=ps
        if isinstance(a,str) or isinstance(b,str): print(type(u).__name__,name,"ERR",a if isinstance(a,str) else"",b if isinstance(b,str) else ""); continue
        same = a.shape==b.shape and np.allclose(a,b,rtol=1e-5,atol=1e-5)
        moved = not(o.shape==b.shape and np.allclose(o,b,rtol=1e-5,atol=1e-5))
        print(type(u).__name__,name,"OK" if same else "*** DIFFERENT", "" if moved else "(setting has no effect here)")
def seta(k,v): return (lambda u: setattr(u,k,v),{k:v})
TF=dict(v0=474.,vmax=250.,rh=5.76e-4,rp=2.86e-3,fns=2.28e-3,X_threshold=3000.)
def tak(**kw): return TakacsClarifier(**{**dict(name="u",model=m,area=100.,height=4.,underflow_Q=500.,particulate_species=["X","XI"],tss_factors={"X":.75,"XI":.75}),**kw})
sp=dict(TF,X_threshold=500.,v0=200.)
def edsp(u): u.settling_params["v0"]=200.; u.settling_params["X_threshold"]=500.
cmp(lambda **k: StorageTank(**{**dict(name="u",model=m,volume=1000.,output_flow=800.),**k}),{"vol":seta("volume",600.),"out":seta("output_flow",1500.),"level":(lambda u:(setattr(u,"level_setpoint",300.),setattr(u,"level_gain",5.)),{"level_setpoint":300.,"level_gain":5.}),"full":seta("full_fraction",.52),"init":seta("initial_fraction",.2)})
cmp(lambda **k: IFASUnit(**{**dict(name="u",model=m,volume=100.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=4e-4,conditions=T,n_layers=2,diffusivity=1e-4,dynamic_thickness=True,biofilm_density=1e4,detachment_rate=100.),**k}),{"vol":seta("volume",50.),"nl":seta("n_layers",4),"diff":seta("diffusivity",2e-4),"den":seta("biofilm_density",2e4),"det":seta("detachment_rate",300.),"law":(lambda u:(setattr(u,"detachment_rate",0.),setattr(u,"detachment_law","balance")),{"detachment_rate":0.,"detachment_law":"balance"}),"Lf":seta("biofilm_thickness",8e-4),"ssa":seta("specific_surface_area",250.),"bl":seta("boundary_layer",3e-4),"md":seta("matrix_diffusivity",1e-7),"static":(lambda u:(setattr(u,"dynamic_thickness",False)),{"dynamic_thickness":False})})
