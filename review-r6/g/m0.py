import aquakin, warnings
warnings.simplefilter('ignore')
from aquakin.plant.catalog import shipped_models
from aquakin_ui import forms
import yaml
for m in sorted(__import__('pathlib').Path('/home/user/aquakin/aquakin/models').glob('*.yaml')):
    n=aquakin.load_model(m.stem)
    from aquakin.core.phases import particulate_species
    P=set(particulate_species(n)); d=dict(zip(n.species,map(float,n.default_concentrations())))
    print('##',m.stem,'time',getattr(n,'time_unit',None),'tss',n.lumped_tss,'oxygen->',forms._oxygen(list(n.species)),'cond',n.condition_defaults() if callable(n.condition_defaults) else n.condition_defaults, 'req',list(getattr(n,'conditions_required',[]) or []))
    print('  ',' '.join(f"{'*' if s in P else ''}{s}[{n.species_units.get(s)}]={d[s]:g}" for s in n.species))
