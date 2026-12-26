"""Edit a zone of an ActivatedSludgeTank in place (plant.units['basin_aer'], the only way plant.units offers), then save the
plant. RIGHT: from_spec(to_spec()) has the volume and kLa of the plant in memory, so its steady state is the same
(as an ordinary CSTRUnit edited the same way gives)."""
from tiny import *
from aquakin.plant import *
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); FEED=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=5.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
from aquakin.plant import TankZone
def mk(): 
    p=Plant('x',time_unit='d'); p.add_unit(ActivatedSludgeTank('basin',a,zones=[TankZone('anox',1000.),TankZone('aer',3000.,aerated=True,kla=120.)],conditions={'T':293.15},input_port_names=['feed','ras'],internal_recycle=20000.))
    p.add_unit(IdealClarifier('clar',a,underflow_Q=10300.)); p.add_unit(SetpointSplitter('s',a,{'ras':10000.},remainder_port='was'))
    p.add_influent('f',a.influent(FEED,Q=10000.),to='basin.feed'); p.connect('basin','clar'); p.connect('clar.underflow','s'); p.connect('s.ras','basin.ras'); return p
def eff(p): r=p.steady_state(); return {k:round(float(np.asarray(p.outputs_at(0.,r.state)[('clar','overflow')].C)[a.species_index[k]]),2) for k in('SNH','SNO')},bool(r.converged)
p=mk(); print('as built      ',eff(p))
p.units['basin_aer'].volume=1000.; p.units['basin_aer'].aeration=Aeration(kla=40.)
print('edited, in memory (RIGHT)',eff(p)); spec=p.to_spec(); q=Plant.from_spec(spec)
print('edited, saved and reopened (GOT)',eff(q),spec['units']['basin']['zones'][1])
p=mk(); p.units['basin_recycle'].output_port_flows['recycle' if 'recycle' in p.units['basin_recycle'].output_port_flows else 'internal_recycle']=60000.; print('recycle x3 in memory',eff(p),'reopened GOT',eff(Plant.from_spec(p.to_spec())))
p=mk(); p._unit_groups['basin'].group.internal_recycle=60000.; print('group object edited (ignored by solve, saved)',eff(p),eff(Plant.from_spec(p.to_spec())))
