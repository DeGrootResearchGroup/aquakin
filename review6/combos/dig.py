import sys,os,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.plant.bsm import *; from aquakin import canonical_content
H=os.path.dirname(os.path.abspath(__file__)); S=pickle.load(open(H+'/wet/h_bsm2_bypass_storm_as_is.pkl','rb'))[0][3]; a=mod('adm1'); m=bsm2_asm1_model(); p=build_bsm2(m,a,do_control=True,bypass=InfluentBypass()); p.add_influent('feed',load_bsm2_influent('storm',m)); y=S['state']; b=p.states_by_unit
A,B=(np.asarray(b(jnp.asarray(y[i]))['digester']) for i in (672,-1)); c=np.asarray(canonical_content(a,'COD')); d=(B-A); un=p.units['digester']; print(un.volume,{k:v for k,v in un.compartment_volumes(jnp.asarray(A),p._params_for_unit('digester',p.default_parameters())).items()})
tot=0
for n,cc,dd in zip(a.species,c,d):
    v=300. if 'gas' in n else 3400.; tot+=cc*dd*v; print(n,cc,round(float(cc*dd*v)),end=' | ')
print('\ntotal',tot)
