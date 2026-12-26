from lib import *
import aquakin; print(aquakin.__file__)
warnings.simplefilter('ignore')
def go(mix):
    p=Plant('x',time_unit='d')
    for n in ('m1','m2'): p.add_unit(MixerUnit(n,['in'],a))
    p.add_unit(ADM1DigesterUnit('d',b,volume=3400.)); 
    p.add_influent('f',InfluentSeries.constant(a,Q=178.5,T=288.15,**S),to='m1'); p.connect('m1','d',translator=ASM1toADM1(a,b)); src='d'
    if mix: p.add_unit(MixerUnit('j',['in'],b)); p.connect('d','j'); src='j'
    p.connect(src,'m2',translator=ADM1toASM1(b,a)); ss=p.steady_state(); show(f'mixer {mix} conv {bool(ss.converged)}',p.outputs_at(0.,ss.state)[('m2','out')])
go(0); go(1)
# E: negative pattern
try:
    p=Plant('y',time_unit='d'); p.add_unit(MixerUnit('m',['in'],a)); p.add_influent('f',InfluentExpression(a,Q='100+150*sin(2*pi*t)',composition={'SI':10.}),to='m'); print('neg flow',float(p.outputs_at(.75,p.initial_state())[('m','out')].Q))
except Exception as e: print('E',type(e).__name__,e)
