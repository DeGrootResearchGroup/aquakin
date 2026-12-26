"""A plausible on/off law on asm1: nitrification tank, full air while ammonia > 2, else low air, daily load. AD vs FD (step study).
Run with a law name: nh4 | tss_dose"""
import sys,os,time; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.influent import InfluentExpression
m=aquakin.load_model("asm1"); j=m.species_index["SNH"]
def mk(sp=5.,law="40+200*step([SNH]-sp)"):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit(name="t",model=m,volume=6000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="SO",kla_signal="k",do_sat=8.)))
    p.add_unit(ExpressionController("c",model=m,signal_name="k",law=law,constants={"sp":sp})); p.connect("t.out","c.measured")
    p.add_influent("f",InfluentExpression(m,Q=2000.,composition={"SNH":"30+20*sin(2*pi*t)","SS":60.,"XB_H":30.,"XB_A":5.,"XS":60.,"SALK":9.}),to="t.in"); return p
for sp in (5.,10.,15.):
    p=mk(sp); y0=p.initial_state()
    for n,v in (("SNH",20.),("XB_A",80.),("XB_H",800.),("SALK",7.),("SO",1.)): y0=y0.at[m.species_index[n]].set(v)
    te=jnp.linspace(0.,3.,25)
    try: s=p.solve((0.,3.),t_eval=te,y0=y0)
    except Exception as e: print(sp,type(e).__name__,str(e)[:150],flush=True); continue
    print("sp",sp,"SNH",np.round(np.asarray(s.state[:,j]),2),flush=True)
    i=p.parameter_index("asm1.muA"); q=p.default_parameters(); o=lambda s:s.state[-3:,j]
    for h in (1e-3,1e-4):
        try: a,b=[p.solve((0.,3.),t_eval=te,y0=y0,params=q.at[i].add(d),rtol=1e-8).state[-3:,j] for d in(h,-h)]; print("  FD",h,np.asarray(a-b)/2/h,flush=True)
        except Exception as e: print("  FD",type(e).__name__)
    try: print("  AD",np.asarray(p.dynamic_sensitivity(output_fn=o,t_span=(0.,3.),t_eval=te,wrt=["asm1.muA"],mode="forward",y0=y0)).ravel(),flush=True)
    except Exception as e: print("  AD",type(e).__name__,str(e)[:150],flush=True)
