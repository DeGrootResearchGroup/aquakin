"""Alkalinity through a digester. Net alkalinity (SALK - SNH/14 + NO3/14, mol/m3) of a stream is changed only by reactions that make or take
charge; in this pair of models no reaction of adm1 touches the strong ions S_cat/S_an, so (S_cat - S_an) must leave as it came in, and it
equals the sludge's own net alkalinity (electroneutrality, VFA in = 0). RIGHT: net alkalinity out = in (+0). Digester at steady state."""
from tiny import *
from aquakin.plant import *
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); b=aquakin.load_model('adm1')
bsm={'SI':28.07,'SS':48.95,'XI':10361.7,'XS':20375.,'XB_H':10210.,'XB_A':553.3,'XP':3204.6,'SO':.25,'SNO':1.69,'SNH':28.9,'SND':4.68,'XND':906.,'SALK':7.15}
class Fixed(ASM1toADM1):
    def _inorganic_carbon_charge(self,*z):
        ic,c,n=super()._inorganic_carbon_charge(*z); return ic,n,c
for name,cls,T,Top in (('shipped',ASM1toADM1,308.15,308.15),('ions the right way round',Fixed,308.15,308.15),('55 C digester, T_op left 35 C',ASM1toADM1,328.15,308.15),('55 C digester, T_op 55 C',ASM1toADM1,328.15,328.15)):
  for salk in (7.15,30.):
    c={**bsm,'SALK':salk}
    p=Plant('x',time_unit='d'); p.add_unit(MixerUnit('m',['in'],a)); p.add_unit(ADM1DigesterUnit('d',b,volume=3400.,conditions={'T':T})); p.add_unit(MixerUnit('out',['in'],a))
    p.add_influent('f',a.influent(c,Q=178.5),to='m'); p.connect('m','d',translator=cls(a,b,T_op=Top)); p.connect('d','out',translator=ADM1toASM1(b,a,T_op=Top))
    ss=p.steady_state(); o=p.outputs_at(0.,ss.state)[('out','out')]; z=dict(zip(a.species,np.asarray(o.C))); st=p.named_state(ss.state)['d']
    print(f"{name}, SALK {salk}: conv {bool(ss.converged)} pH {float(p.units['d'].operating_pH(ss.state,p._params_for_unit('d',p.default_parameters()))):.3f} reject SNH {z['SNH']:.0f} SALK {z['SALK']:.2f}; net alk in {c['SALK']-c['SNH']/14+c['SNO']/14:.2f} out GOT {z['SALK']-z['SNH']/14:.2f}; S_cat {st['S_cat']:.4f} S_an {st['S_an']:.4f}")
