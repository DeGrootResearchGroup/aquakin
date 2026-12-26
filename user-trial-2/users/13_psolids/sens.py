import plantlib as L, sys
from final import *
def line(tag,p,sol,ss,Qw):
    n=p.named_state(ss.state); m=p.sludge_age(sol); e=sol.stream("effluent")
    print("%-30s Qw %.0f SRTsys %.1f tanks %.1f MLSS %.0f waste %.0f effTSS %.1f PO4 %.2f TP %.2f NH4 %.2f SLR %.0f"%(tag,Qw,m.SRT,sum(n[t]["XTSS"]*v for t,v in zip(("anaer","anox","aer"),(1,2,5)))/(m.solids_wasted+m.solids_effluent),n["aer"]["XTSS"],m.solids_wasted,g(e,"XTSS"),g(e,"SPO4"),p.evaluate(sol).effluent["TP"]["mean"],g(e,"SNH4"),float(sol.stream("to_clar").Q[0])*n["aer"]["XTSS"]/1e3/900),flush=True)
p=build(90.,Qw=377.,mode="xmeoh"); ss,sol,par=solve(p,"xmeoh"); y=ss.state
mb=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,25),y0=y,params=par); print(p.mass_balance(mb).summary())
for tag,Qw,iss,over in [("base",377,90.,{}),("less waste",320,90.,{}),("ISS 120",377,120.,{}),("v0,vmax -30%",377,90.,{"clar.v0":474*.7,"clar.vmax":175.}),
      ("rh +50%",377,90.,{"clar.rh":.000576*1.5}),("iTSS XI,XS .75->.9 BM .9->1",377,90.,{})]:
    p=build(iss,"xmeoh",Qw=float(Qw))
    if "iTSS" in tag: continue
    ss,sol,par=solve(p,"xmeoh",y0=y,**over); line(tag,p,sol,ss,Qw)
# clay in XMeOH but forgetting to switch off the metal chemistry
p=build(90.,"xmeoh",Qw=377.); ss,sol,par=solve(p,"xtss",y0=y); line("XMeOH, kPRE left on",p,sol,ss,377)
