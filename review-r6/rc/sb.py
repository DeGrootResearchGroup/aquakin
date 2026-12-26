import aquakin,yaml,numpy as np,sys
t=yaml.safe_load(open('tpl/sbr/flowsheet.yaml'))
for v in (True,False):
    t['units']['tank']['aeration']['temperature_correction']=v; open('work/sb.yaml','w').write(yaml.safe_dump(t)); p=aquakin.Plant.from_spec('work/sb.yaml')
    s=p.solve((0.,20.),t_eval=np.linspace(15,20,501)); print(v,{k:round(float(np.mean(np.asarray(s.C_named('tank',k)))),3) for k in('SNH','SNO','SO')})
