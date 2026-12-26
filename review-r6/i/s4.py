from s1 import *
import json
def modelwarn():
    d=W/'i_readd'; shutil.rmtree(d/'studies',ignore_errors=True)
    s=study(d,'st','kind: simulate\nobservables: [{stream: effluent, channels: [TSS]}]')
    for k in range(3): st=run_study(s,replace=k>0); print(k,[(w['class'],w['message'][:90]) for w in st.warnings]); aquakin.load_model_from_file(d/'models/asm1_tank.yaml')
    s2=study(d,'sc','kind: scenarios\nscenarios: {a: {}, b: {tank.kla: 50}}\nstreams: [effluent]'); print([(w['class'],w.get('scenarios')) for w in run_study(s2).warnings])
    import subprocess; r=subprocess.run([sys.executable,'-m','aquakin','study','run',str(s),'--replace','--json'],capture_output=True,text=True,stdin=subprocess.PIPE if 0 else None); print(r.stdout.splitlines()[-1][:400],r.stderr[-300:])
def acetate():
    from m1 import dig,Plant
    import jax.numpy as jnp
    from aquakin.utils.composition import composition_table
    m=aquakin.load_model('adm1'); F=dict(S_ac=20.,S_IC=0.1,S_IN=0.03,S_cat=0.28); p=dig(m,170.,feed=F)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); r=p.steady_state()
    C=np.asarray(p._split_state(r.state)['d0'])[:m.n_species]; T=composition_table(m); liq=sum(T.get(s,{}).get('COD',0)*C[i] for i,s in enumerate(m.species) if m.species_phases.get(s)!='gas'); ind={s:round(float(C[i]),4) for i,s in enumerate(m.species) if C[i]>1e-3 and T.get(s,{}).get('COD')}
    print('COD in 20.0, COD leaving in liquid',round(float(liq),3),'-> share turned to CH4/H2 gas',round(1-float(liq)/20,3)); print(ind); print([str(x.message) for x in w])
if __name__=='__main__':
    for f in (modelwarn,acetate): T(f)
