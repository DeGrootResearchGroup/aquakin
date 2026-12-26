src=open('rank.py').read().split("for c in ('D','A','E','modified_E'):")[0]; exec(src)
import yaml,time
F=getattr(aquakin,'design_from_candidates')
print(inspect.signature(F))
for c in ('D','A','E'):
    try: o=F(r,[mk(*C[n]) for n in names],['ka','kb','kc','kd'],2,criterion=c,subset=['ka']); print(c,{k:(str(v)[:120]) for k,v in vars(o).items()})
    except Exception as e: print(c,type(e).__name__,str(e)[:300])
from aquakin.study import run_study
R=d/'p'; f=R/'studies/s'; f.mkdir(parents=True); (R/'m.yaml').write_text((d/'m.yaml').read_text())
f.joinpath('study.yaml').write_text(yaml.safe_dump({'study':dict(kind='design',reactor={'model':'../../m.yaml'},observed=['A'],free=['ka','kb','kc','kd'],subset=['ka'],sigma=.1,criterion='D',time_bounds=[.2,8.],experiments=[{'initial':{'A':5.},'t_obs':[1.,2.,4.]}])}))
try: run_study(f); print((f/'results/design.yaml').read_text()[:500])
except Exception as e: print('study',type(e).__name__,str(e)[:300])
