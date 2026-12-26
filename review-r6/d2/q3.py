import aquakin,json,os,shutil,numpy as np,jax.numpy as jnp
exec(open('q1.py').read().split('def loads')[0])
from aquakin.study import *
shutil.rmtree('ph',ignore_errors=True)
for u in 'dh':
    f=1. if u=='d' else 1/24
    os.makedirs(f'ph/{u}'); p=plant(u); p.to_spec(f'ph/{u}/flowsheet.yaml')
    create_study(f'ph/{u}','sim',{'kind':'simulate','streams':['effluent'],'observables':[{'stream':'effluent','channels':['TSS','SNH','Q']}]})
    create_study(f'ph/{u}','perm',{'kind':'evaluate','simulation':'sim','limits':[{'stream':'effluent','channel':'TSS','max':30.,'basis':'load'}],'costs':{'energy_price':.12}})
    run_study(f'ph/{u}/studies/sim'); run_study(f'ph/{u}/studies/perm')
    print(u,open(f'ph/{u}/studies/perm/results/compliance.csv').read())
    e=study_results(f'ph/{u}/studies/perm'); print({k:e['evaluation'].get(k) for k in('energy','cost','carbon','notes','compliant')})
