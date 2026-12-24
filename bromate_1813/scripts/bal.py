import aquakin,numpy as np
from collections import OrderedDict
# oxidation number of Br (sum), bromine atoms, and oxidizing equivalents held by each species
Br={'Br-':(1,-1),'HOBr':(1,1),'BrO2-':(1,3),'BrO3-':(1,5),'Br':(1,0),'BrO':(1,2),'BrO2':(1,4),'BrOH':(1,0),'Br2r':(2,-1)}
Ox={'O3':2,'OH':1,'CO3rad':1}
for v in ['a','b01','b94','b98','c01','c98']:
    m=aquakin.load_model_from_file(f'../yaml/{v}.yaml'); m.check_units()
    N=np.asarray(m.compute_stoich(m.default_parameters())); print('==',v,m.n_species,'species',m.n_reactions,'reactions')
    for r,row in zip(m.reaction_names,N):
        d=dict(zip(m.species,row)); atoms=sum(d.get(s,0)*a for s,(a,_) in Br.items()); gain=sum(d.get(s,0)*o for s,(a,o) in Br.items())
        taken=-sum(d.get(s,0)*e for s,e in Ox.items())
        print(f'  {r:22s} dBr={atoms:+.2f} oxidant e- taken={taken:+.2f} Br e- given={gain:+.2f} {"" if abs(taken-gain)<1e-9 and abs(atoms)<1e-9 else "<-- differs"}')
