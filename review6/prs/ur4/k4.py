src=open('sep.py').read(); exec(src[:src.index("with warnings.catch_warnings(record=True)")])
warnings.simplefilter('ignore'); K=compiled(kg(d2)); G=compiled(with_amounts_in_smaller_units(kg(d2))); cv=np.array([cf(G.species_units[s],K.species_units[s]) for s in G.species]); ix=G.species_index
C=np.asarray(G.default_concentrations()).copy(); c={'T':jnp.asarray([293.15])}
for no in(2000.,10.,1.,.3,.01):
    for o2 in(2000.,.5):
        C[ix['SNO3']]=no; C[ix['SO2']]=o2; f=lambda m,s:np.asarray(m.dCdt(jnp.asarray(C*s),m.default_parameters(),c,0))/s; a,b=f(G,1.),f(K,cv); d=abs(a-b)/np.maximum(abs(a),1e-9*abs(a).max()); i=int(d.argmax()); print(TREE,'SNO3',no,'SO2',o2,'g/m3: largest relative difference of dC/dt',f'{d.max():.1e}',G.species[i],a[i],b[i])
P=getattr(G,'spec',None)
for n in ('KNO3',): pass
import itertools
gp,kp=dict(zip(G.parameters,np.asarray(G.default_parameters()))),dict(zip(K.parameters,np.asarray(K.default_parameters())))
r={n:kp[n]/gp[n] for n in gp if gp[n]}; print({n:round(v,6) for n,v in r.items() if abs(v-1)>1e-9 and abs(v-1e-3)>1e-9})
