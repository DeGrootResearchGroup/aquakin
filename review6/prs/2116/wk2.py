import aquakin.study as st,json,subprocess,sys,os
from aquakin.plant.spec import load_spec_file
import shutil
shutil.rmtree('g_wk',ignore_errors=True); shutil.copytree('g06b','g_wk'); A=os.path.abspath('g_wk/asm1/studies/')+'/'
def t(n,f):
    try: print(n,'->',str(f())[:200])
    except Exception as e: print(n,'-> ERR',type(e).__name__,str(e).replace('\n',' ')[:420])
snap=A+'dyn/snapshot'; sp=load_spec_file(snap+'/flowsheet.yaml')
t('mass_balance',lambda:st.study_mass_balance(A+'dyn'))
t('charts',lambda:st.study_charts(A+'dyn',stream='tank',channels=['SNH']))
t('charts TKN',lambda:st.study_charts(A+'dyn',stream='tank',channels=['TKN']))
t('comparison',lambda:st.study_comparison([A+'dyn',A+'scen']))
t('plant_choices',lambda:st.plant_choices(sp,base_dir=snap))
t('simulation_study',lambda:st.simulation_study(sp,base_dir=snap))
t('update',lambda:st.update_study(A+'dyn',st.read_study(A+'dyn')))
t('mass_balance2',lambda:st.study_mass_balance(A+'eval'))
from aquakin.study import rebuild
print([n for n in dir(rebuild) if 'def' in str(type(getattr(rebuild,n))) or callable(getattr(rebuild,n))])
