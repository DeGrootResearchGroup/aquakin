src=open('sep.py').read(); src=src.replace('rtol=1e-8)','rtol=1e-9,atol=P.initial_state()*0+1e-9*(1e-3 if "smaller" not in m.name else 1.))'); exec(src[:src.index("with warnings.catch_warnings(record=True)")])
warnings.simplefilter('ignore')
import dataclasses
def lim(d):
    o=kg(d); q=o.get('positivity_limiter') or o['model'].get('positivity_limiter'); print('ur5 limiter',q)
    if isinstance(q,dict):
        q['threshold']=q.get('threshold',1e-3)/1000
        if q.get('thresholds'): q['thresholds']={a:b/1000 for a,b in q['thresholds'].items()}
    return o
K=compiled(lim(d2)); G=compiled(with_amounts_in_smaller_units(kg(d2))); cv=np.array([cf(G.species_units[s],K.species_units[s]) for s in G.species])
g=np.random.default_rng(0); C=np.asarray(G.default_concentrations())*g.uniform(.5,1.5,len(cv)); c={'T':293.15}
a=np.asarray(G.dCdt(jnp.asarray(C),G.default_parameters(),{k:jnp.asarray([v]) for k,v in c.items()},0)); b=np.asarray(K.dCdt(jnp.asarray(C*cv),K.default_parameters(),{k:jnp.asarray([v]) for k,v in c.items()},0))/cv
print(TREE,'kinetics g against kg, largest relative difference',np.max(abs(a-b)/np.maximum(abs(a),1e-9*abs(a).max())))
for m in(G,K):
    o,_=run(G,m); print(m.name,{k:o[k] for k in('cl.overflow.SNO3','cl.overflow.SO2','cl.overflow.SNH4','th.underflow.TSS') if k in o})
