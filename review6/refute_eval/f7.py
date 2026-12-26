import aquakin,warnings,pathlib
warnings.simplefilter('ignore')
from aquakin.plant.metrics import effluent_quality_index
import jax.numpy as jnp
need={'SNH','SND','XND','XB_H','XB_A','XP','XI'}
for n in sorted(f.stem for f in pathlib.Path(aquakin.__file__).parent.joinpath('models').glob('*.yaml')):
    m=aquakin.load_model(n); s=set(m.species_index)
    if {'SNH','SNO'}<=s:
        try: r=effluent_quality_index(jnp.array([0.,1.]),jnp.stack([m.default_concentrations()]*2),jnp.array([1000.,1000.]),m)
        except Exception as e: r=(type(e).__name__,str(e)[:80])
        print(n,'missing',sorted(need-s),r)
