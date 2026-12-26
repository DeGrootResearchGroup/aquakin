from s1 import *
from aquakin.plant import Plant
def mix():
    d=project('mix','Q: 50, composition: {A: 10}')
    (d/'models/decay2.yaml').write_text('model: {name: decay2, extends: ./decay.yaml}\n')
    f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('decay: {source: models/decay.yaml}','decay: {source: models/decay.yaml}\n  decay2: {source: models/decay2.yaml}').replace('tank: {kind: cstr, model: decay,','tank: {kind: cstr, model: decay2,'))
    P=Plant.from_spec(f); print(P.parameter_names()); 
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); c=P.check(); print(c)
    s=study(d,'sw','kind: scenarios\nsweep: {decay.dec.k: [0.5, 1, 4]}\nstreams: [effluent]\nobservables: [{stream: effluent, channels: [A]}]'); st=run_study(s); print(st.state,st.warnings,st.notes)
    from aquakin.study import study_results; print({k:v for k,v in study_results(s)['runs'].items()} if 'runs' in study_results(s) else '')
    c=study(d,'fi','kind: fisher\nfree: [decay.dec.k]\nt_obs: [1, 2]\nobservables: [{stream: effluent, channels: [A]}]\nsigma: 0.1')
    try: print(run_study(c).state, study_results(c))
    except Exception as e: print('EXC',e)
if __name__=='__main__': T(mix)
