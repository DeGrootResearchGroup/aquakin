exec(open('a.py').read().split("for u in 'dh': T('load '")[0])
from aquakin.study import *; import os,shutil
from aquakin.plant import stream_chart

shutil.rmtree('ph',ignore_errors=True)
for u in 'dh':
    os.makedirs(f'ph/{u}'); plant(u).to_spec(f'ph/{u}/flowsheet.yaml')
    def sc():
        create_study(f'ph/{u}','sc',{'kind':'scenarios','scenarios':{'more':{'t.kla':(80. if u=='d' else 80/24)}},'limits':[{'stream':'effluent','channel':'TSS','max':20.,'basis':'load'}]})
        run_study(f'ph/{u}/studies/sc'); return open(f'ph/{u}/studies/sc/results/comparison.csv').read()
    T('scen '+u,sc)
