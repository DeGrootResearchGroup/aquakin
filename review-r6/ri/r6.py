import yaml,numpy as np,aquakin
from pathlib import Path
from aquakin.plant import Plant
H=Path(__file__).parent
good="""model: {name: mine, extends: asm1}
reactions:
- {name: decay_heterotrophs, stoichiometry: {XI: f_P, XP: null}}
- {name: decay_autotrophs, stoichiometry: {XI: f_P, XP: null}}
"""
d=H/'p_XPc'; (d/'good.yaml').write_text(good)
for src in ('models/mine.yaml','good.yaml'):
    s=yaml.safe_load((d/'flowsheet.yaml').read_text()); s['models']['mine']={'source':src}
    p=Plant.from_spec(s,base_dir=d); r=p.steady_state(); n=p.named_state(r.state)['tank']
    print(src,r.converged,{k:round(n[k],2) for k in('XI','XP','XS','XB_H','XB_A')},'part COD',round(sum(n[k] for k in('XI','XP','XS','XB_H','XB_A')),2))
try:
    from matplotlib.mathtext import MathTextParser
    for t in ('$K_H_co2$','$K_H$'):
        try: MathTextParser('path').parse(t); print(t,'ok')
        except Exception as x: print(t,str(x).splitlines()[-1][:120])
except ImportError as e: print(e)
