"""A simulate + evaluate study on a plant with the heat-balance temperature model and temperature-corrected aeration, reopened from disk, against the live solution. RIGHT: live."""
from heat import *
from aquakin.study import run_study,study_results,read_results,study_mass_balance
import shutil,yaml
from aquakin.plant import InfluentExpression
D=pathlib.Path(__file__).parent/'proj'/'heat'; shutil.rmtree(D,ignore_errors=True); D.mkdir(parents=True)
def mk():
    p=aquakin.Plant('h',time_unit='d'); p.set_temperature_model(HeatBalanceTemperature())
    u=unit('mbr',Ta); u.initial_concentrations=None; p.add_unit(u); F=InfluentExpression(m1,Q="1000",composition={"SS":60.,"SNH":30.,"SALK":7.,"SND":10.},T="288.15+8*sin(2*pi*t)"); p.add_influent('feed',F,to='u.feed'); p.register_stream('effluent','u.permeate'); p.register_stream('wastage','u.waste'); return p
p=mk(); p.to_spec(str(D/'flowsheet.yaml'))
def st(n,**k): d=D/'studies'/n; d.mkdir(parents=True); (d/'study.yaml').write_text(yaml.safe_dump({'study':k})); run_study(d); return d
a=st('sim',kind='simulate',time=dict(t_span=[0,2],t_eval=dict(start=0,stop=2,num=97)),streams=['effluent']); b=st('ev',kind='evaluate',simulation='sim')
s=p.solve((0.,2.),jnp.linspace(0,2,97)); e=p.evaluate(s); r=study_results(b)['evaluation']
print('energy study',r['energy'],'\nlive',e.energy); print('sludge',r['sludge'],e.sludge); print('eff',r['effluent']['TKN'],e.effluent['TKN'])
x=read_results(a,'stream:wastage'); y=p.stream(s,'wastage'); print('rebuilt T',np.abs(np.asarray(x['columns']['wastage.T'])+273.15-np.asarray(y.T)).max() if 'wastage.T' in x['columns'] else list(x['columns']))
print('mb',study_mass_balance(a)['components']['N']['imbalance'],p.mass_balance(s).components['N'].imbalance)
