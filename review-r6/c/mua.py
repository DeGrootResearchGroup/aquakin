import aquakin,yaml,numpy as np
s=yaml.safe_load(open('tpl/tank/flowsheet.yaml'))
for mu,V in ((0.8,3000.),(0.1,3000.),(0.8,300.)):
    s['models']['asm1']={'source':'shipped','parameters':{'muA':mu}}; s['units']['tank']['volume']=V
    p=aquakin.Plant.from_spec(s); r=p.solve((0.,1.),t_eval=np.array([1.]),y0=p.steady_state().state)
    C={k:float(r.C_named('tank',k)[-1]) for k in('SNH','SND','XND','XB_H','XB_A','XP','XI','SNO')}
    print(mu,V,'SNH %.2f NOx %.2f TKN %.2f'%(C['SNH'],C['SNO'],C['SNH']+C['SND']+C['XND']+.086*(C['XB_H']+C['XB_A'])+.06*(C['XP']+C['XI'])))
