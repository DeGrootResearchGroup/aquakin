import aquakin, numpy as np, glob
for f in ('tpl/sbr/flowsheet.yaml','work/b3/flowsheet.yaml'):
    p=aquakin.Plant.from_spec(f); a=p.units['tank'].aeration; print(f,'temperature_correction',a.temperature_correction)
    s=p.solve(t_span=(0.,20.),t_eval=np.linspace(15.,20.,501))
    st=s.stream('tank.effluent') if hasattr(s,'stream') else None
    C=np.asarray(s.C_named('tank','SNH')) if hasattr(s,'C_named') else None
    print(' tank SNH mean',C.mean(),' SO max',np.asarray(s.C_named('tank','SO')).max(),' SNO mean',np.asarray(s.C_named('tank','SNO')).mean())
