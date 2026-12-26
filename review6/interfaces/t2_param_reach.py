import numpy as np, aquakin, jax.numpy as jnp, sys, os, pathlib, warnings
from aquakin.plant import ASM1toADM1, ADM1toASM1, ADM1DigesterUnit
H=pathlib.Path(__file__).parent
(H/"asm1x.yaml").write_text("""model:
  name: asm1
  extends: asm1
  description: x
parameters:
  aaa_extra: {value: 0.001, units: "-"}
  KNH_H: {value: 0.05, units: g_N/m3}
expressions:
  rho_hetero_aerobic:  "aaa_extra*0*muH + muH * [SS] / (KS + [SS]) * [SO] / (KOH + [SO]) * [SNH] / (KNH_H + [SNH]) * [XB_H]"
""")
d=aquakin.load_model("adm1"); a=aquakin.load_model("asm1"); al=aquakin.load_model("asm1_ammonia_limitation")
ax=aquakin.load_model_from_file(H/"asm1x.yaml")
print(list(a.param_index)[:5],list(ax.param_index)[:5], a.param_index["i_XB"],ax.param_index["i_XB"],ax.name)
feed=dict(SI=30,SS=5,XI=8000,XS=4000,XB_H=15000,XB_A=800,XP=6000,SO=0,SNO=0,SNH=30,SND=2,XND=200,SALK=6)
def run(water,built,over):
    p=aquakin.Plant("p",time_unit="d")
    p.add_unit(aquakin.CSTRUnit("buf",water,volume=10.0,input_port_names=["in"],conditions={"T":293.15}))
    p.add_unit(ADM1DigesterUnit("dig",d,volume=3400.0))
    p.connect("buf","dig",translator=ASM1toADM1(built,d))
    p.add_influent("f",water.influent(feed,Q=170.0),to="buf.in")
    pv=np.asarray(p.default_parameters()).copy(); ix=p._plant_param_index()
    for k,v in over.items(): pv[ix[k]]=v
    st=p._split_state(p.initial_state())
    C=np.array([feed[s] for s in water.species],float); st=dict(st); st["buf"]=jnp.asarray(C)
    inp,_,_=p._unit_inputs_and_signals(jnp.asarray(0.),st,jnp.asarray(pv))
    y=np.asarray(inp["dig"][list(inp["dig"])[0]].C)
    P={k:pv[ix[f"{water.name}.{k}"]] for k in("i_XB","i_XP")}
    g=lambda s:C[water.species_index[s]]
    Nin=g("SNH")+g("SND")+g("XND")+P["i_XB"]*(g("XB_H")+g("XB_A"))+P["i_XP"]*(g("XP")+g("XI"))
    D={k:pv[ix[f"adm1.{k}"]] for k in("N_aa","N_I")}
    h=lambda s:y[d.species_index[s]]
    Nout=14000*(h("S_IN")+D["N_aa"]*(h("S_aa")+h("X_pr"))+D["N_I"]*(h("S_I")+h("X_I")))
    return Nin,Nout
for lab,w,b,o in[("same",a,a,{}),("same,i_XB.07",a,a,{"asm1.i_XB":.07}),
  ("ammlim, built with asm1",al,a,{}),("ammlim, built with asm1, i_XB.07",al,a,{"asm1_ammonia_limitation.i_XB":.07}),("ammlim right, .07",al,al,{"asm1_ammonia_limitation.i_XB":.07}),
  ("ext asm1 (same name), built with shipped",ax,a,{}),("ext right",ax,ax,{})]:
    print(lab,"N in %.1f N out %.1f"%run(w,b,o))
