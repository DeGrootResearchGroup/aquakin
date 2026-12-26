import sys,yaml,warnings,numpy as np,aquakin
from pathlib import Path
from aquakin.plant import Plant
from aquakin.plant.model_edit import *
D=Path(__file__).parent/'work/i_readd'   # as saved by the editor (br1.js)
m=aquakin.load_model_from_file(D/'models/asm1_tank.yaml')
hand=D/'hand.yaml'; hand.write_text("""model: {name: asm1_tank, extends: asm1}
reactions:
- {name: decay_heterotrophs, stoichiometry: {XI: f_P, XP: null}}
- {name: decay_autotrophs, stoichiometry: {XI: f_P, XP: null}}
""")
mh=aquakin.load_model_from_file(hand)
for n,x in (('editor',m),('as the panel showed it',mh)):
    S=np.asarray(x.compute_stoich(x.default_parameters())); i=x.reaction_names.index('decay_heterotrophs')
    print(n,{s:round(float(S[i,x.species_index[s]]),4) for s in x.species if S[i,x.species_index[s]]},'COD in particulates made per g decayed',round(float(sum(S[i,x.species_index[s]] for s in ('XI','XS','XP') if s in x.species_index)),4))
from aquakin.plant.spec import check_spec
print('Checks tab:',{k:v for k,v in check_spec(yaml.safe_load((D/'flowsheet.yaml').read_text()),base_dir=str(D)).items() if k in('error','errors','warnings','unit_issues')})
out=[]
for mod in ('models/asm1_tank.yaml','hand.yaml'):
    s=yaml.safe_load((D/'flowsheet.yaml').read_text()); s['models']['asm1_tank']={'source':str(D/mod)}
    p=Plant.from_spec(s,base_dir=D); y=p.steady_state(); C=np.asarray(p._split_state(y.state)['tank'])[:m.n_species]; mm=p.units['tank'].model
    out.append({k:round(float(C[mm.species_index[k]]),3) for k in ('XI','XS','XB_H','XP')}); print(mod,out[-1],'effluent COD',float(np.asarray(mm.measure('COD',C[None]))[0]) if hasattr(mm,'measure') else sum(C[:7]))
