"""A plant profile (one tank, chain A->B->C->D, A measured at the outlet) of k1 beside k2, k3 that it does not see; the same with all seen; and the time of a first and a repeated profile."""
from cases import *; from aquakin.plant import *; from aquakin.plant import Plant
def pl():
    p=Plant('w',time_unit='s'); p.add_unit(CSTRUnit('t',c,volume=10.,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('f',c.influent({'A':1.},Q=1.),to='t.in'); return p
p=pl(); t=jnp.asarray(T[:5]); q=p.default_parameters(); names=p.parameter_names(); K=[n for n in names if n.split('.')[-1] in('k1','k2','k3')]; print(K)
y0=p.initial_state(); s=p.solve((0.,20.),t,q); a=np.asarray(p.stream(s,'t.out').C_named('A')); b=np.asarray(p.stream(s,'t.out').C_named('B')); 
def go(lab,ch,obs,free,right,n=2):
    for i in range(n):
        s0=time.time()
        with warnings.catch_warnings(record=True) as Wn:
            warnings.simplefilter('always')
            r=plant_profile_likelihood(p,obs,t,free,target='t',observed_channels=ch,grid=np.linspace(.05,.2,21),profile_param=free[0],**E)
        print(f"{TREE} plant {lab} RIGHT {right:.5f} GOT {r.delta:.5f} ci {r.ci} {time.time()-s0:.0f}s",sorted({str(w.message)[:90] for w in Wn if 'x64' not in str(w.message)}),flush=True)
go('A, k2 k3 unseen',['A'],(a+W[:5])[:,None],K,rise(5,4)); go('B, both seen',['B'],(b+.3*W[:5])[:,None],K[:2],rise(5,3),1)
s0=time.time(); 
for i in range(2): run(f'reactor, repeat {i}',rc,(A(T[:5])+W[:5])[:,None],T[:5],['k1','k2'],rise(5,4),observed_species=['A'])
