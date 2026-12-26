import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import Plant, CSTRUnit, InfluentSeries
from aquakin.core.phases import particulate_species
from aquakin.plant._constants import lumped_tss_state, lumped_tss_weights, tss_weights
print(aquakin.__file__)
import aquakin.schema.loader as L
names="adm1 asm1 asm1_ammonia_limitation asm2d asm2d_chemp asm2d_tud asm3 asm3_2step asm3_2step_anammox asm3_2step_comammox asm3_2step_n2o asm3_2step_n2o_nhx asm3_biop asmn_n2o ozone_bromate precipitation_metal_phosphate precipitation_metal_phosphate_bounded precipitation_metal_phosphate_equilibrium precipitation_struvite_calcite uv_h2o2 wats_sewer".split()
CN={'T':(20. if 0 else 293.15),'pH':7.,'OH_scavenging':1e5,'fluence_rate':1.,'A_V':50.,'X_BF':10.}
def cond(m):
    import re
    try: CSTRUnit("t",m,1.,["in"],conditions=CN); return CN
    except ValueError as e:
        bad=re.findall(r"'(\w+)'",str(e).split("[")[1].split("]")[0]); return {k:v for k,v in CN.items() if k not in bad}
def tank(m,infl):
    p=Plant("p",time_unit=m.time_unit); p.add_unit(CSTRUnit("t",m,1000.,["in"],conditions={**cond(m),**({"T":20.} if m.name=="wats_sewer" else {})})); p.add_influent("f",infl,to="t.in"); return p
def W(m,C,Q=100.):
    C=np.asarray(C); 
    try: return tank(m,InfluentSeries(t=jnp.array([0.,10.]),Q=jnp.array([Q,Q]),C=jnp.asarray(np.tile(C,(2,1))),model=m)).check().warnings
    except Exception as e: return [f"ERR {type(e).__name__} {str(e)[:100]}"]
for n in names:
    m=aquakin.load_model(n); st=lumped_tss_state(m); ps=particulate_species(m)
    d=np.asarray(m.default_concentrations())
    try: w=tss_weights(m); lw=lumped_tss_weights(m) if st else None
    except Exception as e: w=lw=str(e)[:80]
    print("==",n)
    print("   defaults:",W(m,d))
    z=np.zeros(m.n_species); print("   clean water:",W(m,z))
    if st:
        for s in ps:
            if s!=st:
                c=z.copy(); c[m.species_index[s]]=10.; r=W(m,c); 
                if not r: print("   no warning with only",s)
