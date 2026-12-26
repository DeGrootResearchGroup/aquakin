"""An interface built with load_model("asm1") on a water line that runs a model derived from asm1
(same species, so connect accepts it). RIGHT: nitrogen entering the digester = nitrogen of the sludge by
the water line's own contents (hand sum), as the same plant gives with the interface built on its model."""
import numpy as np, aquakin, jax.numpy as jnp, pathlib, warnings
from aquakin.plant import ASM1toADM1, ADM1toASM1, ADM1DigesterUnit
H=pathlib.Path(__file__).parent; d=aquakin.load_model("adm1"); a=aquakin.load_model("asm1")
(H/"asm1_low.yaml").write_text("model:\n  name: asm1_low\n  extends: asm1\n  description: x\nparameters:\n  i_XB: {value: 0.07}\n")
# keeps the name asm1, one parameter fewer
(H/"asm1_noamm.yaml").write_text("model:\n  name: asm1\n  extends: asm1\n  description: x\nremove:\n  reactions: [ammonification]\n  expressions: [%s]\n  parameters: [ka]\n")
low=aquakin.load_model_from_file(H/"asm1_low.yaml")
txt=(H/"asm1_noamm.yaml").read_text()
ex=[]
for e in ("rho_ammonification","X"):
    try:
        (H/"asm1_noamm.yaml").write_text(txt%e if e!="X" else txt.replace("  expressions: [%s]\n",""));noam=aquakin.load_model_from_file(H/"asm1_noamm.yaml");break
    except Exception as x: print(x)
print("i_XB index shipped/variant",a.param_index["i_XB"],noam.param_index["i_XB"])
feed=dict(SI=30,SS=5,XI=8000,XS=4000,XB_H=15000,XB_A=800,XP=6000,SO=0,SNO=0,SNH=30,SND=2,XND=200,SALK=6)
def run(water,built,over={}):
    p=aquakin.Plant("p",time_unit="d")
    p.add_unit(aquakin.CSTRUnit("buf",water,volume=1.0,input_port_names=["in"],conditions={"T":293.15}))
    p.add_unit(ADM1DigesterUnit("dig",d,volume=3400.0)); 
    p.connect("buf","dig",translator=ASM1toADM1(built,d))
    p.add_influent("f",water.influent(feed,Q=170.0),to="buf.in")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); p.check()
    P=p.parameter_values(over)
    s=p.solve(t_span=(0,60),t_eval=np.linspace(0,60,241),params=P)
    mb=p.mass_balance(s,params=P); st=p._split_state(s.state[-1])
    b=np.asarray(st["buf"]); g=lambda n:b[water.species_index[n]]; ix=water.param_index
    pw=np.asarray(p._params_for_unit("buf",P)); iB,iP=pw[ix["i_XB"]],pw[ix["i_XP"]]
    sl=g("SNH")+g("SND")+g("XND")+iB*(g("XB_H")+g("XB_A"))+iP*(g("XP")+g("XI"))
    inp,_,_=p._unit_inputs_and_signals(jnp.asarray(60.),st,P); y=np.asarray(list(inp["dig"].values())[0].C); h=lambda n:y[d.species_index[n]]
    pd=np.asarray(p._params_for_unit("dig",P)); q=lambda n:pd[d.param_index[n]]
    into=14000*(h("S_IN")+q("N_aa")*(h("S_aa")+h("X_pr"))+q("N_I")*(h("S_I")+h("X_I")))
    dg=np.asarray(st["dig"])
    print(f"  sludge N {sl:.1f}  N into digester {into:.1f} ({100*(into/sl-1):+.1f}%)  dig S_IN {14000*dg[d.species_index['S_IN']]:.1f} gN/m3  balance N rel {mb['N'].relative_imbalance:.4f} warnings {[str(x.message)[:80] for x in w]}")
for lab,w,b,o in(("derived i_XB=0.07, interface on asm1",low,a,{}),("  RIGHT",low,low,{}),("variant named asm1 with ka removed, interface on shipped asm1",noam,a,{}),("  RIGHT",noam,noam,{})):
    print(lab); run(w,b,o)
