"""Editor open; a script (an assistant, a text editor) adds a condition to the project's model and its value to the flowsheet.
The editor reloads the flowsheet, the user changes the tank's volume, applies and saves."""
from h import *
import aquakin, numpy as np
d=tank('stale'); (d/'models').mkdir(); mf=d/'models/mine.yaml'; f=d/'flowsheet.yaml'
mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 6.0}\n')
f.write_text(f.read_text().replace('asm1: {source: shipped}','mine: {source: models/mine.yaml}').replace('model: asm1','model: mine')); e=ed(f); sel(e,'tank'); sel(e,'feed'); e.follow_disk()
mf.write_text('''model: {name: mine, extends: asm1}
parameters:
  muH: {value: 6.0}
conditions:
  - {name: inhib, default: 1.0, description: nitrification activity factor}
reactions:
  - {name: aerobic_growth_autotrophs, rate: "{inhib} * rho_auto_aerobic"}
''')
f.write_text(f.read_text().replace('conditions: {T: 293.15}','conditions: {T: 293.15, inhib: 0.2}'))
def run(t):
    p=aquakin.Plant.from_spec(f); s=p.solve((0.,20.),t_eval=np.array([20.])); print(t,p.units['tank'].volume,yaml.safe_load(f.read_text())['units']['tank']['conditions'],'SNH',round(float(s.C_named('tank','SNH')[-1]),3))
run('script wrote'); e.follow_disk(); print(e.state.message); sel(e,'tank'); print('form shows',{k:v for k,v in show(e).items() if 'cond' in k or k=='volume'},'checks',chk(e)[0])
print(ap(e,'tank',volume='3100')); print('checks',chk(e)[0]); e.save(); print(e.state.message[-40:]); run('after the volume edit')
e2=ed(f); sel(e2,'tank'); print('a freshly started editor shows',{k:v for k,v in show(e2).items() if 'cond' in k})
