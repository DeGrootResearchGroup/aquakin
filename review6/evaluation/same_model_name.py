"""Two compiled variants of asm1 with one name (i_XB as the model default differs), in one plant: does the balance read each with its own content?"""
import aquakin, jax.numpy as jnp, numpy as np, dataclasses,tempfile,re,glob
from aquakin.plant import *
f=glob.glob('/home/user/aquakin/aquakin/models/asm1.yaml')[0]; s=open(f).read()
import yaml
print([l for l in s.splitlines() if 'i_XB' in l][:3])
m1=aquakin.load_model('asm1')
s2=re.sub(r'(i_XB:\s*\{value:\s*)[0-9.]+',r'\g<1>0.05',s); assert s2!=s
q=tempfile.mktemp(suffix='.yaml'); open(q,'w').write(s2); m2=aquakin.load_model_from_file(q)
p=aquakin.Plant('n',time_unit='d')
try:
    p.add_unit(aquakin.CSTRUnit('a',m1,volume=500.,input_port_names=['in'],conditions={'T':288.15}))
    p.add_unit(aquakin.CSTRUnit('b',m2,volume=500.,input_port_names=['in'],conditions={'T':288.15}))
    p.add_influent('f1',InfluentSeries.constant(m1,Q=100.,XS=100.,XB_H=100.,SNH=20.,SALK=7.),to='a'); p.add_influent('f2',InfluentSeries.constant(m2,Q=100.,XS=100.,XB_H=100.,SNH=20.,SALK=7.),to='b')
    st=p.solve(t_span=(0,2),t_eval=jnp.linspace(0,2,3),balance=True); print(p.mass_balance(st).summary()); print(p.parameters if hasattr(p,'parameters') else '')
except Exception as e: print('GOT',type(e).__name__,str(e)[:300])
