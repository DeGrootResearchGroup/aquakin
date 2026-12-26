import shutil,yaml,aquakin,warnings
from aquakin.study import run_study
warnings.simplefilter('ignore')
shutil.rmtree('g_f',ignore_errors=True); shutil.copytree('g06/adm1/studies/fisher','g_f/studies/fisher')
f='g_f/studies/fisher/study.yaml'; d=yaml.safe_load(open(f)); d['study']['t_span']=[0.5,2.0]; yaml.safe_dump(d,open(f,'w'))
run_study('g_f/studies/fisher',replace=True); print(open('g_f/studies/fisher/results/fisher.csv').read(),'0.6.0: 85039.64248696543')
