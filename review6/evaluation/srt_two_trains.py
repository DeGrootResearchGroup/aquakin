"""Two parallel asm1 trains (each: 1000 m3 tank, ideal clarifier, wastage), effluents and wastages mixed.
RIGHT: SRT = solids in both tanks / solids leaving in both clarifiers' overflow and both wastages, by hand
from the steady states and flows (0.75*(XI+XS+XB_H+XB_A+XP))."""
import warnings; warnings.simplefilter('default')
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
m=aquakin.load_model('asm1')
def build(names,reg=True):
    p=aquakin.Plant('two',time_unit='d')
    p.add_unit(RatioSplitter('split',m,{'a':0.5,'b':0.5}) )
    for x,cl,sp in names:
        p.add_unit(aquakin.CSTRUnit('aer_'+x,m,volume=1000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=200.)))
        p.add_unit(IdealClarifier(cl,m,underflow_Q=1400.))
        p.add_unit(SetpointSplitter(sp,m,{'ras':1350.},remainder_port='waste'))
    p.add_unit(MixerUnit('effmix',['a','b'],m)); p.add_unit(MixerUnit('wmix',['a','b'],m))
    p.add_influent('feed',InfluentSeries.constant(m,Q=3000.,SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SNH=30.,SND=7.,XND=10.,SALK=7.),to='split')
    for x,cl,sp in names:
        p.connect('split.'+x,f'aer_{x}.feed'); p.connect('aer_'+x,cl); p.connect(cl+'.underflow',sp)
        p.connect(sp+'.ras',f'aer_{x}.ras'); p.connect(cl+'.overflow','effmix.'+x); p.connect(sp+'.waste','wmix.'+x)
    p.register_stream('effluent','effmix.out'); 
    if reg: p.register_stream('wastage','wmix.out')
    p.effluent_endpoint='effmix.out'
    return p

def hand(p,sol):
    w=np.array([0.75 if s in('XI','XS','XB_H','XB_A','XP') else 0 for s in m.species])
    inv=sum(np.asarray(sol.unit_state('aer_'+x))[-1]@w*1000 for x in 'ab')
    out=0
    for s in ('effmix.out','wmix.out'):
        q=p.stream(sol,s); out+=float(q.Q[-1])*(np.asarray(q.C)[-1]@w)
    return inv/out
if __name__=='__main__':
    for reg in (True,False):
        p=build([('a','clarifier','underflow_split'),('b','clarifier_2','split_2')],reg)
        st=p.steady_state(); sol=p.solve(t_span=(0,1),t_eval=jnp.linspace(0,1,5),y0=st.state)
        print('wastage registered' if reg else 'wastage not registered', 'GOT sludge_age SRT',p.sludge_age(sol).SRT,'RIGHT',hand(p,sol))
        if reg: print('   evaluate SRT', p.evaluate(sol).sludge['SRT'])
