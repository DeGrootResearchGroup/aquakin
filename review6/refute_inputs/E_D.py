"""E: how the negative Q arises naturally, whether a clip in the text works, constants amplitude, and a negative composition.  D: workaround."""
from lib import *
def q(**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            p=Plant('y',time_unit='d'); p.add_unit(MixerUnit('m',['in'],a)); p.add_influent('f',InfluentExpression(a,**k),to='m'); o=p.outputs_at(.75,p.initial_state())[('m','out')]; r=(float(o.Q),float(o.C[a.species_index['SNH']]))
        except Exception as e: r=type(e).__name__+': '+str(e)[:160]
    print(k,'->',r,[str(x.message)[:80] for x in w])
q(Q='100+150*sin(2*pi*t)',composition={'SNH':10.})
q(Q='max(100+150*sin(2*pi*t),0)',composition={'SNH':10.})
q(Q='-5',composition={'SNH':10.}); q(Q=-5.,composition={'SNH':10.})
q(Q='100',composition={'SNH':'10+20*sin(2*pi*t)'})
q(Q='Q0*(1+A*sin(2*pi*t))',composition={'SNH':10.},constants={'Q0':100.,'A':1.2})
try: InfluentSeries(a,t=np.array([0.,1.]),Q=np.array([1.,-1.]),C=np.zeros((2,a.n_species)))
except Exception as e: print('series:',type(e).__name__,e)
try: print(a.influent({'SNH':-3.},Q=5.).C)
except Exception as e: print('neg conc:',type(e).__name__,e)
