from h import *
import aquakin, yaml, numpy as np
d=tankp=project('bsm1','tss'); f=d/'flowsheet.yaml'; s=yaml.safe_load(f.read_text())
c=s['units']['clarifier']; print(c)
c={'kind':'clarifier','model':'asm1','area':1500.0,'height':4.0,'underflow_Q':c['underflow_Q'],'init_underflow_Q':c['underflow_Q'],'init_feed_tss':3300.0}
s['units']['clarifier']=c; f.write_text(yaml.safe_dump(s,sort_keys=False))
def run(t):
    p=aquakin.Plant.from_spec(f); r=p.solve((0.,60.),t_eval=np.array([60.])); ef=p.stream(r,'effluent'); u=p.units['clarifier']; print(t,u.tss_factors,{k:round(float(ef.C_named(k)[-1]),3) for k in('XB_H','XI','SNH','SNO')},'tank5 XB_H',round(float(r.C_named('tank5','XB_H')[-1]),1))
run('default'); e=ed(f); sel(e,'clarifier'); print('shown',[r for r in rows(e) if r['key']=='tss_factors'][0])
e.apply_form(setr(e,tss_factors=[{'name':'XS','value':'0.8'}])); print(e.state.sel_errors,e._check_unit('clarifier'),e._check_plant()); e.save(); print(e.state.message); run('one factor')
