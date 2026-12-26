import warnings,yaml,shutil,re
from pathlib import Path
import numpy as np, aquakin
from aquakin.plant import Plant
from aquakin.study import create_study,run_study
from aquakin.utils.result_files import write_named_values
H=Path(__file__).parent; d=H/'p_state'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(H/'tank0',d)
f=d/'flowsheet.yaml'; spec=yaml.safe_load(f.read_text()); spec['units']['feed']['composition']={'SS':80.,'XS':150.,'SNH':30.,'XB_H':30.,'SALK':7.}
(d/'models').mkdir(exist_ok=True)
def mod(dc): (d/'models/m2.yaml').write_text(f"""model: {{name: m2, extends: asm1}}
species:
- {{name: XB_N, units: g_COD/m3, phase: particulate{dc}, composition: {{COD: 1.0, N: i_XB}}}}
reactions:
- {{name: growth_new, rate: "0.8*monod([SNH],1.0)*monod([SO],0.4)*[XB_N]", stoichiometry: {{XB_N: 1, SNH: -5, SNO: 4.9, SO: -18}}}}
- {{name: decay_new, rate: "0.05*[XB_N]", stoichiometry: {{XB_N: -1, XS: 1}}}}
""")
P1=Plant.from_spec(spec,base_dir=d); s=P1.steady_state(); write_named_values(d/'old_state.yaml',P1.named_state(s.state)); print((d/'old_state.yaml').read_text()[:400]); 
s2=yaml.safe_load(yaml.safe_dump(spec)); s2['models']={'m2':{'source':'models/m2.yaml'}}
for u in s2['units'].values(): u['model']='m2'
f.write_text(yaml.safe_dump(s2)); (d/'studies/a').mkdir(parents=True); shutil.copy(d/'old_state.yaml',d/'studies/a/old_state.yaml'); (d/'studies/a/study.yaml').write_text('study:\n  kind: simulate\n  initial_state: old_state.yaml\n  time: {t_span: [0, 60], t_eval: [0, 60]}\n  streams: [effluent]\n  states: all\n')
for dc in ('',', default_concentration: 0.0',', default_concentration: 50.0'):
    mod(dc); print('----',dc or 'no default_concentration')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); st=run_study(d/'studies/a',replace=True)
    print('status',st.state,'kept',st.warnings,'py',[str(x.message)[:200] for x in w])
    for g in (d/'studies/a/results').rglob('*.csv'):
        t=g.read_text(); L=t.splitlines()
        if 'XB_N' in L[0] and 'state' in g.name.lower() or g.name=='final_state.csv':
            print(g.name,[l for l in L if 'XB_N' in l][:3] if len(L)>3 else dict((k,(a,b)) for k,a,b in zip(L[0].split(','),L[1].split(','),L[2].split(',')) if 'XB_N' in k))
    p=Plant.from_spec(s2,base_dir=d); y=p.state_from_named(P1.named_state(s.state)); print('start XB_N',p.named_state(y)['tank']['XB_N'],'plant default',p.named_state(p.initial_state())['tank']['XB_N'])
