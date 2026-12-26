"""The digested sludge passes an ADM1 mixer (two digesters in parallel joined before the reject line; here one stream through
a one-port mixer) before ADM1toASM1; or the raw sludge an ADM1 splitter after ASM1toADM1. A mixer with one inlet changes nothing,
so RIGHT: the same reject stream as with the interface wired straight to the digester."""
from tiny import *
from aquakin.plant import *
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); b=aquakin.load_model('adm1')
S={'SI':28.07,'SS':48.95,'XI':10361.7,'XS':20375.,'XB_H':10210.,'XB_A':553.3,'XP':3204.6,'SO':.25,'SNO':1.69,'SNH':28.9,'SND':4.68,'XND':906.,'SALK':7.15}
def run(before,after,k=1.0,T=308.15):
    p=Plant('x',time_unit='d'); p.add_unit(MixerUnit('m',['in'],a)); p.add_unit(ADM1DigesterUnit('d',b,volume=3400.,conditions={'T':T})); p.add_unit(MixerUnit('out',['in'],a))
    c={**S,'XND':S['XND']*k}
    p.add_influent('f',a.influent(c,Q=178.5,T=288.15),to='m')
    if before: p.add_unit(MixerUnit('pre',['in'],b)); p.connect('m','pre',translator=ASM1toADM1(a,b)); p.connect('pre','d')
    else: p.connect('m','d',translator=ASM1toADM1(a,b))
    if after: p.add_unit(MixerUnit('post',['in'],b)); p.connect('d','post'); p.connect('post','out',translator=ADM1toASM1(b,a))
    else: p.connect('d','out',translator=ADM1toASM1(b,a))
    ss=p.steady_state(); z=p.outputs_at(0.,ss.state)[('out','out')]; d=dict(zip(a.species,np.asarray(z.C)))
    pr=p._params_for_unit('d',p.default_parameters())
    return f"conv {bool(ss.converged)} digester pH {float(p.units['d'].operating_pH(ss.state,pr)):.3f}; reject SALK {d['SALK']:.2f} mol/m3, SNH {d['SNH']:.0f} g N/m3, SALK/SNH {d['SALK']/(d['SNH']/14):.3f} mol/mol, T {float(z.scalars['T']):.2f} K"
for k in (1.,3.):
    print('N x',k); print('  RIGHT direct        ',run(0,0,k)); print('  GOT mixer after     ',run(0,1,k)); print('  GOT mixer before    ',run(1,0,k)); print('  GOT both',run(1,1,k))
