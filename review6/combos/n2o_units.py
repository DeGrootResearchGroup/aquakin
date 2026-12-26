"""N2O stripped by an IFAS, an MBR and an SBR: direct_n2o_emission vs by hand.
RIGHT: N2O balance of the whole plant from saved states: in-out-accum+reaction = stripped; and kLa*(C-0)*V integral."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
m=mod('asm3_2step_n2o_nhx'); x=m.species_index; print(list(m.species))
FE={k:v for k,v in dict(SS=60.,SI=30.,SNHX=30.,SNH=30.,XI=50.,XS=150.,XH=30.,SALK=6.,SHCO=6.,SNH4=30.).items() if k in m.species}
SD={k:v for k,v in dict(XH=1500.,XAOB=60.,XNOB=30.,XA=60.,XI=800.,XS=50.,SHCO=5.,SALK=5.,SO2=1.,SNO2=1.,SNHX=10.,SNH4=10.,SN2O=.1).items() if k in m.species}
part=[s for s in m.species if s[0]=='X']
def run(u,port,tu='d'):
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(u); p.add_influent('f',InfluentExpression(m,Q='1000+300*sin(2*pi*t)',composition=FE),to=port); return p
A=aquakin.Aeration(kla=200.,species='SO2',stripped={'SN2O':.95},alpha=.7); C={'T':293.15,'pH':7.5}
C0=m.concentrations(SD)
from aquakin.plant import SBRAeration
units={'mbr':(MBRUnit('u',m,500.,aeration=A,waste_flow=30.,conditions=C,initial_concentrations=C0),'u',200*.7*.95),
 'ifas':(IFASUnit('u',m,500.,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=3e-4,n_layers=3,conditions=C,aeration=A),'u',200*.7*.95),
 'sbr':(SBRUnit('u',m,[SBRPhase('fill',.1,feed=True),SBRPhase('react',.15,kla=200.),SBRPhase('settle',.05,settle=True),SBRPhase('decant',.1,decant=True),SBRPhase('idle',.1)],full_volume=1500.,decant_flow=5000.,feed_flow=None,settling=InterfaceSettling(400.,200.),particulate_species=part,initial_fraction=.5,conditions=C,oxygen_species='SO2',feed='continuous',initial_concentrations=C0,aeration=SBRAeration(alpha=.7,stripped={'SN2O':.95})),'u.feed',None)}
for k,(u,port,ks) in units.items():
    p=run(u,port); s=p.solve((0.,1.5),jnp.linspace(0,1.5,3001)); st=np.asarray(s.unit_state('u')); t=np.asarray(s.t); c=np.maximum(st[:,x['SN2O']],0)
    if k=='sbr': 
        names=p.state_names()['u']; V=st[:,[i for i,n in enumerate(names) if n.split('.')[-1] in('V','volume')][0]]; on=((t%.5)>=.1)&((t%.5)<.25); ks_=200*.7*.95*on
    else: V=500.; ks_=ks
    R=np.trapezoid(ks_*c*V,t)/1.5/1e3; g=direct_n2o_emission(p,s); g0=direct_n2o_emission(p,p.solve((0.,1.5),jnp.linspace(0,1.5,31)))
    mb=p.mass_balance(s); print(k,'GOT kg/d',float(g),'coarse',float(g0),'RIGHT',R,'mb gas',mb.gas_detail, 'ev', p.evaluate(s,settings=aquakin.EvaluationSettings(grid_factor=.1)).carbon)
