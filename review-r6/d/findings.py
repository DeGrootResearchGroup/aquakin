"""Reproduces the numeric doc findings (docs text vs code)."""
import warnings; warnings.simplefilter('ignore')
import aquakin, glob, inspect, numpy as np, jax.numpy as jnp, re
R='/home/user/aquakin/'
m=aquakin.load_model('ozone_bromate'); C0=m.default_concentrations(); i=m.species_index
def run(pH,rtol,c0=C0): 
    r=aquakin.BatchReactor(m,m.default_conditions().with_(pH=pH),settings=aquakin.SolverSettings(rtol=rtol))
    return float(r.solve(c0,t_span=(0.,600.)).C_named('BrO3-')[-1])
print('1 index.md states',re.search(r'# \[BrO3-\] at 10 min: (\S+)',open(R+'docs/index.md').read()).group(1),'code',run(8.0,1e-6),'rtol 1e-10',run(8.0,1e-10))
# independent route: scipy BDF on model.dCdt
from scipy.integrate import solve_ivp
c=m.default_conditions().with_(pH=8.0).fields; p=m.default_parameters()
import jax; f=jax.jit(lambda y:m.dCdt(y,p,c,0)); J=jax.jit(jax.jacfwd(lambda y:m.dCdt(y,p,c,0)))
s=solve_ivp(lambda t,y:np.array(f(y)),(0,600),np.array(C0),method='BDF',jac=lambda t,y:np.array(J(y)),rtol=1e-9,atol=1e-22)
print('  scipy BDF',s.y[i['BrO3-'],-1])
for d in (42.7,46.25): print('2 dose',d,'umol/L -> BrO3-',1e6*run(7.5,1e-9,C0.at[i['O3']].set(d*1e-6)),'umol/L (limit 0.1)')
print('3 model has',m.n_species,'species',len(m.parameters),'parameters; docs say (12, 6) and (50, 7)')
a=aquakin.load_model('asm1')
from aquakin.plant.bsm import load_bsm1_influent
from aquakin.plant import read_influent_table
t=read_influent_table(R+'aquakin/projects/bsm1/studies/dry_weather/dry_weather.csv',a); b=load_bsm1_influent('dry',a)
print('4 bsm1 template table vs IWA series max diff',float(np.abs(t.C-b.C).max()),float(np.abs(t.Q-b.Q).max()))
print('5',[l for l in open(R+'aquakin/plant/bsm/data/BSM2_rain.csv')][:5])
print('6 loss default: reactor',inspect.signature(aquakin.calibrate).parameters['loss'].default,'plant',inspect.signature(aquakin.Plant.calibrate).parameters['loss'].default,'| priors default',inspect.signature(aquakin.calibrate).parameters['priors'].default)
