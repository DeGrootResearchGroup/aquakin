"""BSM1 project: try asm1_two... another model, save, go back to asm1: are the flowsheet's own 19 parameter values kept?"""
from h import *
import yaml, aquakin, numpy as np
d=project('bsm1','swap'); f=d/'flowsheet.yaml'
def run(tag):
    p=aquakin.Plant.from_spec(f); y=p.steady_state().state; par=p.default_parameters()
    s=p.solve((0.,1.),t_eval=np.array([1.]),y0=y); print(tag,'muA',float(par[p.parameter_index('asm1.muA')]),'muH',float(par[p.parameter_index('asm1.muH')]),'effluent SNH %.3f SNO %.3f'%tuple(float(p.stream(s,'effluent').C_named(k)[-1]) for k in('SNH','SNO')))
run('before')
e=ed(f); sel(e,'tank1'); print([ (m) for m in e.doc.model_names()][:12])
i=[k for k,x in enumerate(rows(e)) if x['key']=='model'][0]
e.reshape_form(rows(e),i,'asm3'); e.use_model('asm1','asm3'); print(e.state.message)
e.save(); print('SAVE',e.state.message); print('models in file',list(yaml.safe_load(f.read_text())['models']))
sel(e,'tank1'); e.reshape_form(rows(e),i,'asm1'); e.use_model('asm3','asm1'); print(e.state.message)
e.save(); print('SAVE',e.state.message); print('asm1 entry',yaml.safe_load(f.read_text())['models']['asm1'])
print('errors',[ (u,x) for u in e.doc.units if (x:=e._check_unit(u))], e._check_plant())
run('after')
