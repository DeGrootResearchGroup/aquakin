import warnings; warnings.simplefilter('ignore')
import os,aquakin,jax,jax.numpy as jnp
from aquakin.plant import *
T=os.environ['TREE']; A=aquakin.load_model('asm1')
p=Plant('w',time_unit='d'); u=CSTRUnit('t',A,volume=100.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=1.)); u.size_parameters=True; p.add_unit(u); c=IdealClarifier('c',A,underflow_Q=20.); p.add_unit(c); p.connect('t.out','c.inlet'); p.add_influent('f',A.influent(dict(SI=100.,XI=50.),Q=100.),to='t.in')
print([n for n in p.parameter_names() if n[:2] in('t.','c.','t_')])
v=p.default_parameters()
def go(n,x,how):
    try:
        q=v.at[p.parameter_index(n)].set(x) if how=='vector' else p.parameter_values({n:x}); s=p.solve((0.,1.),t_eval=jnp.array([0.,1.]),params=q); print(T,n,x,how,'solved',float(s.state[-1].sum()))
    except Exception as e: print(T,n,x,how,type(e).__name__,str(e)[:170])
for n in p.parameter_names():
    if n.endswith('capture_efficiency'):
        for x in (1.,1+1e-12,1+1e-6,-1e-17): go(n,x,'vector'); go(n,x,'name')
    if n.split('.')[0]=='t' and 'kla' in n:
        for x in (0.,-1e-17): go(n,x,'vector'); go(n,x,'name')
