"""Steady scenarios study (pn) against direct steady states and plant.evaluate; fisher study against plant_fisher_information. RIGHT: the direct route (itself checked by hand in unc.py)."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.study import read_table; import csv,glob; H=os.path.dirname(os.path.abspath(__file__)); D=H+'/pn'; m=mod('asm1')
T=read_table(D+'/studies/scen/results/comparison.csv'); p=aquakin.Plant.from_spec(D+'/flowsheet.yaml'); w=0; n=0
for i,s in enumerate(T['scenario']):
    q=p.parameter_values({'asm1.muA':.6,**{'base':{},'rec':{'sp.rec':3000.},'cold':{'aerobic.T':283.15,'anoxic.T':283.15}}[s]}); ss=p.steady_state(params=q); ev=p.evaluate(aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None],plant=p,params=q)); 
    for c in T:
        a=c.split('.')
        v=None
        if a[0]=='effluent': v=ev.effluent.get(a[1],{}).get('load' if a[-1]=='load' else 'mean')
        elif a[0] in('sludge','energy') and len(a)==2: v=getattr(ev,a[0]).get(a[1])
        if isinstance(v,float) and isinstance(T[c][i],float): n+=1; r=abs(v-T[c][i])/max(abs(v),1e-9); w=max(w,r); (r>1e-5) and print(s,c,'study',T[c][i],'direct',v)
print('scenarios',T['scenario'],'compared',n,'worst rel',w,'SNH',T.get('limit_2'))
f=plant_fisher_information(p,[PlantObservable('effluent',['SNH','SNO'])],jnp.linspace(0,2,9),['asm1.muA','asm1.KNH_A'],sigma=[.2,.3]); print('direct FIM',f.matrix.tolist())
for g in sorted(glob.glob(D+'/studies/fish/results/*')): print(os.path.basename(g)); (g.endswith('.csv') and 'info' in g or 'fim' in g or 'fisher' in g) and print(open(g).read()[:500])
