"""Finding C. Feed pH by adm1's OWN charge-balance solver of the stream each interface writes at digester pH X: with VFA=0 a neutral stream
must read pH X. RIGHT = X. Also electroneutrality by hand, and the public port bsm2-python run on the same sludge (copy of the BSM2 C code)."""
from lib import *
import math
warnings.simplefilter('ignore')
f=ASM1toADM1(a,b); pr=b.default_parameters(); cond=b.default_conditions() if hasattr(b,'default_conditions') else None
def pH(y):
    d=ADM1DigesterUnit('d',b,volume=1.); 
    return float(d.operating_pH(jnp.asarray(y),pr))
i=b.species_index
for salk in (7.15,30.,60.):
    x=jnp.asarray([{**S,'SALK':salk}[s] for s in a.species])
    for X in (7.0,7.27,7.6):
        y=np.array(f.translate(x,digester_pH=X)); z=y.copy(); z[i['S_cat']],z[i['S_an']]=y[i['S_an']],y[i['S_cat']]
        print(f"SALK {salk:4.0f} digester pH {X}: S_IC {y[i['S_IC']]:.5f} S_IN {y[i['S_IN']]:.5f} S_cat {y[i['S_cat']]:.5f} S_an {y[i['S_an']]:.5f}; stream pH shipped {pH(y):.2f}, ions swapped {pH(z):.2f}, RIGHT {X}")
# hand at 7.27
y=np.array(f.translate(jnp.asarray([S[s] for s in a.species]),digester_pH=7.27)); h=10**-7.27; F=(1/298.15-1/308.15)/8.3145
kc=10**-6.35*math.exp(7646*F); kn=10**-9.25*math.exp(51965*F); kw=1e-14*math.exp(55900*F)
nh4=y[i['S_IN']]*h/(h+kn); hco3=y[i['S_IC']]*kc/(h+kc)
print('hand: NH4',nh4,'HCO3',hco3,'OH-H',kw/h-h,' neutral needs Scat-San =',hco3+kw/h-nh4-h,' shipped',y[i['S_cat']]-y[i['S_an']],' sludge SALK-NH4+NO3',(S['SALK']-S['SNH']/14+S['SNO']/14)/1000)
