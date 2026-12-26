"""Finding 2 by my own route: unsteady inert tracer of nitrogen is awkward, so N is summed by hand at the interface from the water line's own
composition (N of each species from model.element/its parameters) and from ADM1's contents. Cases: interface on another load of asm1 with the SAME
content; derived with i_XB 0.07 set in the file; same with i_XB overridden through params only; a plant built correctly whose tank model is then
swapped in place (custom_flowsheets.md: 'Assign a changed copy of it to the unit'). RIGHT: N out = N in."""
import numpy as np, aquakin, jax.numpy as jnp, warnings, dataclasses
from aquakin.plant import ASM1toADM1, ADM1DigesterUnit
d=aquakin.load_model("adm1"); a=aquakin.load_model("asm1"); a2=aquakin.load_model("asm1"); print("load_model twice gives same object:",a is a2)
low=aquakin.load_model_from_file("../interfaces/asm1_low.yaml"); noam=aquakin.load_model_from_file("../interfaces/asm1_noamm.yaml")
C=dict(SI=30,SS=5,XI=8000,XS=4000,XB_H=15000,XB_A=800,XP=6000,SO=0,SNO=0,SNH=30,SND=2,XND=200,SALK=6)
def plant(w,b):
    p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("buf",w,volume=1.,input_port_names=["in"],conditions={"T":293.15})); p.add_unit(ADM1DigesterUnit("dig",d,volume=3400.))
    p.connect("buf","dig",translator=ASM1toADM1(b,d)); p.add_influent("f",w.influent(C,Q=170.),to="buf.in"); return p
def N(p,over={}):
    w=p.units["buf"].model; P=p.parameter_values(over); pw=dict(zip(w.param_index,np.asarray(p._params_for_unit("buf",P)))); pd=dict(zip(d.param_index,np.asarray(p._params_for_unit("dig",P))))
    st=dict(p._split_state(p.initial_state())); st["buf"]=jnp.asarray([float(C[s]) for s in w.species])
    y=dict(zip(d.species,np.asarray(list(p._unit_inputs_and_signals(jnp.asarray(0.),st,P)[0]["dig"].values())[0].C)))
    i=C["SNH"]+C["SND"]+C["XND"]+pw["i_XB"]*(C["XB_H"]+C["XB_A"])+pw["i_XP"]*(C["XP"]+C["XI"]); o=14000*(y["S_IN"]+pd["N_aa"]*(y["S_aa"]+y["X_pr"])+pd["N_I"]*(y["S_I"]+y["X_I"])); return "N in %.1f out %.1f (%+.1f%%)"%(i,o,100*(o/i-1))
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always")
    print("asm1 / another load of asm1      ",N(plant(a,a2)))
    print("asm1, i_XB=.07 by params, other load",N(plant(a,a2),{"asm1.i_XB":.07}))
    print("derived(.07) / interface on asm1 ",N(plant(low,a)))
    print("derived(.07) / interface on it   ",N(plant(low,low)))
    p=plant(a,a); p.units["buf"].model=low; p.influents["f"]=low.influent(C,Q=170.) ; 
    try: print("built on asm1, model swapped in place",N(p)); p.solve(t_span=(0,1.),t_eval=np.array([1.])); print("   solve ran")
    except Exception as e: print("swap:",type(e).__name__,str(e)[:300])
    print("no-ammonification named asm1 / asm1",N(plant(noam,a)))
print("warnings",[str(w.message)[:150] for w in W])
