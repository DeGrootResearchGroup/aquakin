"""A2O dosing study. Units g/m3, m3/d; SALK in kmol/m3."""
import aquakin, jax.numpy as jnp, warnings
from aquakin.plant import (build_a2o,a2o_influent,a2o_warm_start,DosingUnit,Reagent,FerricDose)
Q=2e4; T=291.15
M=aquakin.load_model("asm2d")
FE_KG_L=0.40*1.42*55.845/162.20      # kg Fe per L product
AC_KG_L=0.80*1.07*64/60.05           # kg COD per L product
FEED=dict(SF=75.,SA=20.,SI=25.,XI=40.,XS=110.,XH=10.,SALK=220/50/1000)
par=dict(zip(M.parameters,map(float,M.default_parameters())))
orgN=75*.03+25*.01+40*.02+110*.04+10*.07; orgP=75*.01+40*.01+110*.01+10*.02
FEED.update(SNH4=38-orgN,SPO4=6.5-orgP)
def ferric_reagent(acid=True):
    fe=FE_KG_L*1e6                    # g Fe/m3
    x=fe*106.867/55.845               # as Fe(OH)3
    return Reagent.from_species(M,XMeOH=x,XTSS=x,SALK=-3*fe/55.845/1000 if acid else 0.,label="FeCl3 40%")
def acetic_reagent():
    s=AC_KG_L*1e6                     # g COD/m3, undissociated acid: -1 eq/mol
    return Reagent.from_species(M,SA=s,SALK=-s/64/1000,label="acetic 80%")
def make(fe_L=0.,ac_L=0.,Qw=400.,Qi=3.,acid=True,do=2.0,T=T,feed=None,area=1500.,Q=Q,Ras=1.):
    p=build_a2o(M,Q_avg=Q,wastage_flow=Qw,internal_recycle_ratio=Qi,ras_ratio=Ras,conditions={"T":T},
                ferric=FerricDose(flow=fe_L/1000))
    p.units["ferric_dose"].reagent=ferric_reagent(acid)
    for u,v in dict(anaer1=750,anaer2=750,anox1=1250,anox2=1250,aer1=2000,aer2=2000,aer3=2000).items():
        p.units[u].volume=float(v)
    for u in("aer1","aer2","aer3"): p.units[u].aeration=aquakin.Aeration(do_setpoint=do,species="SO2")
    p.units["clarifier"].area=area
    # acetic acid goes in the raw feed line, ahead of the anaerobic tanks
    p.add_unit(DosingUnit("acetate",acetic_reagent(),flow=ac_L/1000))
    p.add_influent("feed",a2o_influent(M,Q=Q,T=T,overrides=feed or FEED),to="acetate.in")
    p.connect("acetate.out","front_mix.fresh")
    return p
