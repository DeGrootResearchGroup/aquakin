"""Page advice: copy the new bsm1 template's asm1 parameters: into the old flowsheet."""
import shutil,yaml,aquakin,warnings
from pathlib import Path
from aquakin.study import new_project,run_study,read_results
print(aquakin.__file__); warnings.simplefilter('ignore')
for x in('b1new','b1cp'): shutil.rmtree(x,ignore_errors=True)
new_project('b1new','bsm1'); shutil.copytree('b1','b1cp')
P=yaml.safe_load(open('b1new/flowsheet.yaml'))['models']['asm1'].get('parameters'); print(P and len(P))
s=yaml.safe_load(open('b1cp/flowsheet.yaml')); s['models']['asm1']['parameters']=P; Path('b1cp/flowsheet.yaml').write_text(yaml.safe_dump(s,sort_keys=False))
for f in('b1new','b1cp'):
    run_study(f+'/studies/steady',replace=True); e=yaml.safe_load(open(f+'/studies/steady/results/streams.yaml'))['effluent']; print(f,'SNH',e['SNH'],'SNO',e['SNO'],'(page: 1.73)')
