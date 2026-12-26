"""Studies and scenarios on a flowsheet with a tank group (written by this version), plus BSM1 template's live scenario; compare numbers between versions."""
import warnings,shutil,yaml,numpy as np,aquakin,hashlib
from pathlib import Path
from aquakin.plant import *; from aquakin.study import run_study,freeze_study,check_study
warnings.simplefilter('ignore'); print(Path(aquakin.__file__).parent.parent.name); a=aquakin.load_model('asm1'); R=Path('sp'); shutil.rmtree(R,ignore_errors=True); R.mkdir()
p=Plant('w',time_unit='d'); p.add_unit(ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=Aeration(do_setpoint=2.),internal_recycle=1000.)); p.add_influent('feed',a.influent({"SS": 60.0, "XS": 100.0, "XB_H": 300.0, "XB_A": 30.0,"SNH": 30.0,"SALK": 7.0},Q=2000.),to='basin.in'); p.to_spec(R/'flowsheet.yaml')
T=dict(time={'t_span':[0,.4],'t_eval':[0,.2,.4]},streams=['basin.out'])
for n,q in dict(sim=dict(kind='simulate',**T),pars=dict(kind='simulate',parameters={'basin_aer_aeration.setpoint':1.,'basin_recycle.internal_recycle':4000.},**T),scen=dict(kind='scenarios',scenarios={'b':{},'do':{'basin_aer_aeration.setpoint':1.},'rec':{'basin_recycle.internal_recycle':5000.}},**T),sweep=dict(kind='scenarios',sweep={'basin_aer_aeration.setpoint':[1.,3.]},**T),fis=dict(kind='fisher',free=['asm1.muH'],observables=[{'stream':'basin.out','channels':['SNH']}],t_obs=[.2,.4],sigma=.5)).items():
    d=R/'studies'/n; d.mkdir(parents=True); (d/'study.yaml').write_text(yaml.safe_dump({'study':q}))
    try:
        if n=='sim': freeze_study(d)
        run_study(d); print(n,check_study(d).state,[ (str(x.relative_to(d/'results')),hashlib.md5(x.read_bytes()).hexdigest()[:8]) for x in sorted((d/'results').rglob('*.csv'))])
    except Exception as e: print(n,'ERR',type(e).__name__,str(e)[:300])
