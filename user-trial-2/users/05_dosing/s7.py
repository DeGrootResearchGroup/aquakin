from s6 import *
import s6
def c(fe,ac,Qw):
    pv=p.parameter_values({"ferric_dose.flow":fe/1000,"acetate.flow":ac/1000,"clarifier.underflow_Q":2e4+Qw})
    t=time.time(); ss=p.steady_state(params=pv,y0=a2o_warm_start(p))
    sol=aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,params=pv)
    ev=p.evaluate(sol); n=p.named_state(ss.state); a=n["aer3"]; e=p.stream(sol,"effluent"); w=p.stream(sol,"wastage"); g=lambda s:float(e.C_named(s)[-1])
    # own P balance: elemental P by species
    P=dict(SF=.01,SPO4=1,XI=.01,XS=.01,XH=.02,XPAO=.02,XPP=1,XAUT=.02,XMeP=par["iP_XI"]*0+31/150.8)
    tot=lambda s:sum(f*float(s.C_named(k)[-1]) for k,f in P.items())*float(jnp.ravel(s.Q)[-1])/1000
    Fe=lambda s:(float(s.C_named("XMeOH")[-1])/106.87+float(s.C_named("XMeP")[-1])/150.8)*55.845*float(jnp.ravel(s.Q)[-1])/1000
    r=dict(conv=bool(ss.converged),TP=ev.effluent["TP"]["mean"],PO4=g("SPO4"),TN=ev.effluent["TN"]["mean"],NH4=g("SNH4"),NO3=g("SNO3"),TSS=ev.effluent["TSS"]["mean"],
      sludge=ev.sludge["production"],wasXTSS=float(w.C_named("XTSS")[-1])*float(jnp.ravel(w.Q)[-1])/1000,SRT=ev.sludge["SRT"],MLSS=ev.sludge["MLSS"],alk=g("SALK")*5e4,XPAO=a["XPAO"],XPP=a["XPP"],SA_an=n["anaer2"]["SA"],air=ev.energy["aeration"],
      Pout_kgd=tot(e)+tot(w),Feout=Fe(e)+Fe(w),Fein=fe*FE_KG_L)
    show(f"Qw={Qw} fe={fe} ac={ac}",r,t); return ss,r,ev
if __name__=="__main__":
    for q in [(0,0,250),(2500,0,250),(3500,0,250),(4500,0,250),(1800,0,350),(2500,0,350),(3500,0,350),(0,1500,250),(0,1500,350),(0,2200,350)]: c(*q)
