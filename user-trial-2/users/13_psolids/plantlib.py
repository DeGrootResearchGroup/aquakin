import time, aquakin, jax.numpy as jnp
from aquakin.plant import build_a2o, TakacsClarifier, SetpointSplitter, A2O_WARM_REACTOR_COMPOSITION
model = aquakin.load_model("asm2d")
Q, ISS, T, AREA = 12000.0, 90.0, 289.15, 900.0
# contents of XS and SF lowered so that the feed has the measured TKN 36 and TP 6
NF = (36-27-0.01*20-0.02*60)/(0.03*100+0.04*210)
PF = (6-4.3-0.01*60)/(0.01*100+0.01*210)
BASEP = {"iN_SF":.03*NF,"iN_XS":.04*NF,"iP_SF":.01*PF,"iP_XS":.01*PF}
F0 = build_a2o(model).units["clarifier"].tss_factors       # g TSS per unit of each particulate
PART = list(F0)
def feed(iss, mode):
    c = {"SA":30.,"SI":20.,"SF":100.,"XI":60.,"XS":210.,"SNH4":27.,"SPO4":4.3,"SALK":0.005}
    c["XTSS"] = 0.75*270 + iss
    if mode == "xmeoh": c["XMeOH"] = iss
    return c
def build(iss, mode="xtss", Qw=200.0, V=(1000.,2000.,5000.), do=2.0, name="biop"):
    p = aquakin.Plant(name, time_unit="d"); cond={"T":T}
    p.add_unit(aquakin.CSTRUnit("anaer",model,volume=V[0],input_port_names=["feed","ras"],conditions=cond))
    p.add_unit(aquakin.CSTRUnit("anox",model,volume=V[1],input_port_names=["in","mlr"],conditions=cond))
    p.add_unit(aquakin.CSTRUnit("aer",model,volume=V[2],input_port_names=["in"],conditions=cond,
                                aeration=aquakin.Aeration(do_setpoint=do, species="SO2")))
    p.add_unit(SetpointSplitter("aer_split",model,{"mlr":2.5*Q},remainder_port="to_clar"))
    fac = {k:(1.0 if k=="XTSS" else 0.0) for k in PART} if mode=="xtss" else dict(F0)
    p.add_unit(TakacsClarifier("clar",model,area=AREA,height=4.0,underflow_Q=Q+Qw,init_underflow_Q=Q+Qw,
               particulate_species=PART,tss_factors=fac,tss_factors_per_model_unit=True))
    p.add_unit(SetpointSplitter("sludge_split",model,{"ras":Q},remainder_port="was"))
    p.add_influent("feed",model.influent(feed(iss,mode),Q=Q,T=T),to="anaer.feed")
    for a,b in [("anaer","anox.in"),("anox","aer"),("aer","aer_split"),("aer_split.mlr","anox.mlr"),
                ("aer_split.to_clar","clar"),("clar.underflow","sludge_split"),("sludge_split.ras","anaer.ras")]:
        p.connect(a,b)
    p.effluent_endpoint="clar.overflow"
    for n,e in [("effluent","clar.overflow"),("wastage","sludge_split.was"),("ras","sludge_split.ras"),
                ("internal_recycle","aer_split.mlr"),("to_clar","aer_split.to_clar"),("underflow","clar.underflow")]:
        p.register_stream(n,e)
    return p
def solve(p, mode="xtss", y0=None, **over):
    ov = {**{f"asm2d.{k}":v for k,v in BASEP.items()}, **over}
    if mode=="xmeoh": ov.update({"asm2d.kPRE":0.0,"asm2d.kRED":0.0})
    par = p.parameter_values(ov)
    if y0 is None:
        seed = model.concentrations({**A2O_WARM_REACTOR_COMPOSITION,"XTSS":4500.},base="zero")
        y0 = p.initial_state(overrides={u:seed for u in ("anaer","anox","aer")})
    t0=time.time(); ss = p.steady_state(par,y0=y0)
    sol = aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,params=par)
    print(f"[{p.name}/{mode}] conv={ss.converged} {ss.method} it={ss.iterations} res={ss.residual:.1e} {time.time()-t0:.0f}s",flush=True)
    return ss, sol, par
