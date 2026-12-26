"""Which units the change in BSM2's stored solids comes from, days 7-14 (saved states of wet.py)."""
import pickle, numpy as np, jax, jax.numpy as jnp, aquakin, sys
from aquakin.plant.bsm import *
from aquakin.plant.bsm.bsm2 import *
from aquakin.plant._constants import model_tss_grams
from aquakin.plant.state_layout import layout_inventory
from aquakin.plant.units import unit_model
m=bsm2_asm1_model(); a=aquakin.load_model('adm1')
p=build_bsm2(m,a,do_control=True); p.add_influent('feed',load_bsm2_influent('rain',m)); q=bsm2_parameters(m,a); p.initial_state(); p.default_parameters()
for w in ('rain','storm'):
    F=pickle.load(open(f'wet/h_bsm2_{w}_as_is.pkl','rb'))[0][3]; k=[x for x in F if 'state' in str(x) and np.ndim(F[x])==2 and np.shape(F[x])[0]==1345]
    Y=np.asarray(F[k[0]]); out={}
    for n,u in p.units.items():
        M=unit_model(u); L=u.state_layout()
        if M is None or not L.compartments: continue
        s,z=p._state_layout[n]; pu=p._params_for_unit(n,q); g=model_tss_grams(jnp.eye(len(M.species)),M)
        h=[float(layout_inventory(L,M.species,jnp.asarray(Y[i,s:s+z]),u.compartment_volumes(jnp.asarray(Y[i,s:s+z]),pu),{'T':g})['T'])/1e3 for i in (672,1344)]
        out[n]=(round(h[0]),round((h[1]-h[0])/7,1))
    print(w,{n:v for n,v in out.items()})
