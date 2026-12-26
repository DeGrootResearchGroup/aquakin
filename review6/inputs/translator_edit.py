"""Edit an interface's settings in place (T_op, pK's) on a plant. RIGHT: the RHS of the plant rebuilt from its own spec."""
from tiny import *
from aquakin.plant import *
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); b=aquakin.load_model('adm1')
S={'SI':28.07,'SS':48.95,'XI':10361.7,'XS':20375.,'XB_H':10210.,'XB_A':553.3,'XP':3204.6,'SO':.25,'SNO':1.69,'SNH':28.9,'SND':4.68,'XND':906.,'SALK':7.15}
def mk():
    p=Plant('x',time_unit='d'); p.add_unit(MixerUnit('m',['in'],a)); p.add_unit(ADM1DigesterUnit('d',b,volume=3400.,conditions={'T':308.15})); p.add_unit(CSTRUnit('out',a,volume=50.,input_port_names=['in'],conditions={'T':293.15}))
    p.add_influent('f',a.influent(S,Q=178.5),to='m'); p.connect('m','d',translator=ASM1toADM1(a,b)); p.connect('d','out',translator=ADM1toASM1(b,a)); return p
for n,v in (('T_op',328.15),('pK_a_IN_base',8.),('pK_a_co2_base',7.),('pK_w_base',12.),('frxs_adm',.4),('fsni',.03),('frxs_as',.5),('pK_a_ac_base',7.),('pH_adm',8.)):
    p=mk(); y=p.initial_state(); r0=np.asarray(p.derivative(y))
    for c in p.connections:
        if hasattr(c.translator,n): setattr(c.translator,n,v)
    g=np.asarray(p.derivative(y)); r=np.asarray(Plant.from_spec(p.to_spec()).derivative(y))
    print(f"{n:14s} rel. change of RHS: GOT {np.abs(g-r0).max():.3g}  RIGHT {np.abs(r-r0).max():.3g}  {'SAME' if np.array_equal(g,r) else 'DIFFERENT'}")
