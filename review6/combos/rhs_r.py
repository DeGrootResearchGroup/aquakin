"""Checkout: open 0.6.0's builder specs, evaluate the right-hand side at 0.6.0's state (and its parameters by name). RIGHT: 0.6.0's numbers, but for documented model corrections."""
import sys,os,pickle,pathlib,warnings; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; print(aquakin.__file__); D=pathlib.Path(__file__).parent/'rhs6'
for d in sorted(D.iterdir()):
    r=pickle.load(open(d/'r.pkl','rb')); print('==',d.name)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try: p=aquakin.Plant.from_spec(d/'flowsheet.yaml')
        except Exception as e: print('  SPEC EXC',str(e)[:600]); continue
    for w in W: print('  W',str(w.message)[:200])
    q=p.parameter_values(); pn=p.parameter_names(); old=dict(zip(r['pn'],r['q'])); print('  new-only params',[x for x in pn if x not in old],'gone',[x for x in old if x not in pn]); q=np.asarray(q).copy(); ch={x:(old[x],float(q[i])) for i,x in enumerate(pn) if x in old and abs(q[i]-old[x])>1e-9*abs(old[x])}; print('  defaults changed',dict(list(ch.items())[:12]),len(ch))
    for i,x in enumerate(pn):
        if x in old: q[i]=old[x]
    nm=[u+'.'+n for u,e in p.state_names().items() for n in e]; on=[u+'.'+n for u,e in r['names'].items() for n in e]
    if nm!=on: print('  state names differ',set(nm)^set(on))
    y=np.array([dict(zip(on,r['y'])).get(n,0.) for n in nm])
    for t in (0.,1.3):
        dy=np.asarray(p.derivative(jnp.asarray(y),jnp.asarray(q),t=t)); o=dict(zip(on,r['dy'][t])); g=dict(zip(nm,dy)); sc=np.abs(r['dy'][t]).max(); D_=sorted(((abs(g[n]-o[n])/max(abs(o[n]),abs(g[n]),1e-9),n,o[n],g[n]) for n in on if n in g and abs(g[n]-o[n])>1e-6*max(abs(o[n]),abs(g[n]),1e-3)),reverse=True); print('  t',t,'dy differs in',len(D_),[(n,float(f'{a:.5g}'),float(f'{b:.5g}')) for _,n,a,b in D_[:8]])
        O={'.'.join(k):(float(v.Q),np.asarray(v.C)) for k,v in p.outputs_at(jnp.asarray(t),jnp.asarray(y),jnp.asarray(q)).items()}
        for k,(Q,C) in r['out'][t].items():
            if k not in O: print('  port gone',k); continue
            if abs(O[k][0]-Q)>1e-6*max(abs(Q),1): print('  Q',k,Q,O[k][0])
            if np.abs(O[k][1]-C).max()>1e-6*max(1,np.abs(C).max()): j=np.abs(O[k][1]-C).argmax(); print('  C',k,j,C[j],O[k][1][j])
