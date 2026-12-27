"""jacrev by a feed flow and a tank volume together, the plant built inside the function. RIGHT: a gradient (as each alone gives), equal to differences."""
import warnings; warnings.simplefilter('ignore')
import aquakin,jax,jax.numpy as jnp,os
from aquakin.plant import *
A=aquakin.load_model('asm1'); i=A.species_index['SI']
def f(x,feed=True,vol=True):
    p=Plant('w',time_unit='d'); u=CSTRUnit('a',A,volume=100.,input_port_names=['in'],conditions={'T':293.15}); u.size_parameters=True; p.add_unit(u)
    q=p.default_parameters() if False else None
    p.add_influent('f',A.influent(dict(SI=30.),Q=x[0] if feed else 100.),to='a.in'); q=p.default_parameters()
    if vol: q=q.at[p.parameter_index('a.volume')].set(x[1])
    return p.solve((0.,1.),t_eval=jnp.array([0.,1.]),params=q,y0=p.initial_state().at[i].set(0.)).state[-1,i]
x=jnp.array([100.,100.])
for a,b in ((True,False),(False,True),(True,True)):
    g=lambda x:f(x,a,b)
    fd=[float((g(x.at[k].add(.01))-g(x.at[k].add(-.01)))/.02) for k in (0,1)]
    try: print(os.environ['TREE'],'feed' if a else '','volume' if b else '',jax.jacrev(g)(x),'differences',fd,flush=True)
    except Exception as e: print(os.environ['TREE'],'feed' if a else '','volume' if b else '',type(e).__name__,'differences',fd,flush=True)
