"""Saved statistics of a plant in mg/L (N in mmol/L) on d and h, against my own integrals; the files another tree saved, reopened (whole table and a subset of columns); a study on them."""
from common4 import *; import shutil,yaml; from pathlib import Path
from aquakin.study import run_study,check_study
R0=Path('st5'); R0.mkdir(exist_ok=True); m=model('mg/L',True,'mmol/L')
for c in 'dh':
    p=plant(m,c); s=solve(p,c); f=R0/f'{TREE}_{c}'; shutil.rmtree(f,ignore_errors=True); s.save(f,streams=['effluent'])
    p.to_spec(R0/f'{TREE}_{c}.yaml') if False else None
    for name in ('effluent',):
        st=p.stream(s,name); q=np.asarray(st.Q)*PER[c]
        z=yaml.safe_load((f/'statistics.yaml').read_text())['tables']['streams'].get('streams',{}).get(name)
        own={n:(round(np.trapezoid(q*np.asarray(st.C_named(n)),TD)/np.trapezoid(q,TD),6),round(np.trapezoid(q*np.asarray(st.C_named(n)),TD)/4,4)) for n in 'AXN'}
        print(TREE,c,name,'own (weighted mean, model unit x m3 per day)',own); print('    saved',None if z is None else {n:(round(z['flow_weighted'][n],6),round(z['load'][n],4),z['load_units'][n]) for n in 'AXN' if n in z['load']})
for w in sorted(x for x in R0.iterdir() if x.is_dir() and not x.name.startswith(TREE)):
    r=aquakin.load_results(w); a=r.read('streams',stats=True); b=r.read('streams',columns=['effluent.A','effluent.Q'],stats=True)
    print(TREE,'reopens',w.name,'whole table: streams',str({k:(v['load'].get('A'),v['load_units'].get('A')) for k,v in (a.get('streams') or {}).items()}),'| subset',str(b.get('streams')))
