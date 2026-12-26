"""IdealThickener on models other than ASM1: what underflow solids does it reach?  + ASM1toADM1 with an extended ASM1 + PI default gains."""
import warnings, aquakin, numpy as np, cust
from aquakin.plant.separators import IdealThickener
from aquakin.plant.streams import Stream
import jax.numpy as jnp
from aquakin.plant._constants import model_tss_grams, tss_weights
warnings.simplefilter('always')
def run(m,**kw):
    u=IdealThickener('th',m,5.0,**kw); C=jnp.asarray(m.default_concentrations()); p=jnp.asarray([5.0,98.0])
    o=u.compute_outputs(0.,jnp.zeros(0),{'inlet':Stream(Q=jnp.asarray(100.),C=C,model=m)},p)
    U=o['underflow']; print('  ',m.name,kw.get('tss_species'),'factor',u.tss_factor,'underflow TSS %.2f %% (target 5), Q %.2f'%(float(model_tss_grams(U.C,m))/1e4,float(U.Q)),u.assumed_units())
from aquakin.core.phases import particulate_species as ps
a=aquakin.load_model('asm2d'); run(a,settling_species=ps(a),tss_species=('XTSS',)); run(a,settling_species=ps(a),tss_species=ps(a)); run(a,settling_species=ps(a),tss_species=('XTSS',),tss_factor=1.0)
b=aquakin.load_model('asm3'); run(b,settling_species=ps(b),tss_species=('XSS',));
c=aquakin.load_model('asm1'); run(c)
x=aquakin.load_model_from_file(str(cust.D/'asm1x.yaml')); run(x); run(x,settling_species=ps(x))
print('-- interface')
from aquakin.plant.interfaces import ASM1toADM1
from aquakin.plant.metrics import derived_COD
adm=aquakin.load_model('adm1')
for m in (c,x):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); t=ASM1toADM1(m,adm); C=jnp.asarray(m.default_concentrations()); D=t.translate(C)
        print(m.name,'COD in',float(derived_COD(C,m)),'COD out g/m3',float(jnp.sum(derived_COD(D,adm)))*1000,[str(q.message)[:100] for q in w])
