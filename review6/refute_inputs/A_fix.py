"""A: the suggested fix by hand: evaluate the pH from the mixed adm1 STREAM with adm1's own charge balance. RIGHT: flow-weighted SALK of the two
digesters' own rejects (different feeds, so different pH)."""
from lib import *
warnings.simplefilter('ignore')
g=ADM1toASM1(b,a); D=ADM1DigesterUnit('q',b,volume=1.); pr=b.default_parameters(); k=a.species_index['SALK']
ys=[]
for m in (1.,3.):
    p=Plant('x',time_unit='d'); p.add_unit(ADM1DigesterUnit('d',b,volume=3400.)); p.add_influent('f',a.influent({**S,'XND':S['XND']*m},Q=178.5),to='d',translator=ASM1toADM1(a,b))
    ss=p.steady_state(); ys.append(p.outputs_at(0.,ss.state)[('d','effluent')].C)
al=[float(g.translate(y,digester_pH=D.operating_pH(y,pr))[k]) for y in ys]; m=(ys[0]+ys[1])/2
print('each',al,'RIGHT mix',sum(al)/2,'| stream pH route',float(g.translate(m,digester_pH=D.operating_pH(m,pr))[k]),'| flow-mean pH carried',float(g.translate(m,digester_pH=sum(float(D.operating_pH(y,pr)) for y in ys)/2)[k]),'| GOT pH 7',float(g.translate(m)[k]))
