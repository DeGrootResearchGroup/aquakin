import json,warnings,sys; warnings.filterwarnings('ignore')
import numpy as np, aquakin, jax.numpy as jnp
from cases import *
Q=json.load(open('qs_rates.json'))
def model(name,P,alkset=()):
    m=aquakin.load_model(name); p=np.array(m.default_parameters())
    for k,(q,v) in P.items(): p[m.param_index[k]]=v*(1e-3 if k in alkset else 1)
    return m,jnp.asarray(p)
def run(m,p,s,T):
    C=np.zeros(m.n_species)
    for k,v in s.items(): C[m.species_index[k]]=v
    return np.asarray(m.rates(jnp.asarray(C),p,{'T':jnp.asarray([T])} if T else {},0))
def show(tag,rq,ra,ids,names,tol=1e-9):
    d=np.abs(rq-ra)/np.maximum(np.abs(rq),1e-300); d[(rq==0)&(ra==0)]=0
    print(f'{tag}: max rel {d.max():.2e}'); 
    for i,j in zip(*np.where(d>tol)): print('   state',i,ids[j],names[j],f'qs {rq[i,j]:.8g} aq {ra[i,j]:.8g} rel {d[i,j]:.2e}')
def stoich(tag,q,sa,m,SP,alk,tol=1e-9):
    sq=np.array(q['st']); inv={v:k for k,v in SP.items()}; seen=0
    for j,c in enumerate(q['cmps']):
        if c not in inv: print('   unmapped',c,np.round(sq[:,j],6)[:8]) if np.any(sq[:,j]) else None; continue
        a=sa[:,m.species_index[inv[c]]]; b=sq[:,j]*(alk if c=='S_ALK' else 1)
        for i in np.where(np.abs(a-b)>tol)[0]: seen+=1; print(f'   {tag} {q["ids"][i]:22s}{c:7s} qs {b[i]: .8f} aq {a[i]: .8f} d {a[i]-b[i]: .2e}')
    print(tag,'coefficients differing',seen)
W=sys.argv[1]
if W=='asm1':
  for n,P in (('',P1),('_s',P1s)):
    for name,tag in (('asm1','asm1_exposan'),('asm1','asm1_bsm1st'),('asm1_ammonia_limitation','asm1_default')):
        q=Q[tag+n]; m,p=model(name,P)
        if name!='asm1': i=m.param_index['KNH_H'];p=p.at[i].set(P['KNH_A'][1]); print(' KNH_H set')
        ra=np.array([run(m,p,s,293.15) for s in S1]); show(name+' v '+tag+n,np.array(q['rates']),ra,q['ids'],m.reaction_names)
        stoich(tag+n,q,np.asarray(m.compute_stoich(p)),m,SP1,1/12)
if W=='asm2d':
  for n,P in (('',P2),('_s',P2s)):
    q=Q['asm2d'+n]; m,p=model('asm2d',P,ALK2)
    ra=np.array([run(m,p,{k:v*(1e-3 if k=='SALK' else 1) for k,v in s.items()},293.15) for s in S2]); show('asm2d'+n,np.array(q['rates']),ra,q['ids'],m.reaction_names)
    stoich('asm2d'+n,q,np.asarray(m.compute_stoich(p)),m,SP2,1/12e3)
if W=='adm1':
    q=Q['adm1']; m,p=model('adm1',{})
    names=list(m.reaction_names); 
    ra=[]
    for s in S3:
        t={k:s[k] for k in LIQ}; t['S_gas_h2']=16*s['G_h2'];t['S_gas_ch4']=64*s['G_ch4'];t['S_gas_co2']=s['G_co2']
        ra.append(run(m,p,t,308.15))
    ra=np.array(ra); print(names)
    rq=np.array(q['rates']); rq[:,21]/=12.011
    show('adm1',rq,ra[:,:22],q['ids'],names)
    print('qs pH',[e['pH'] for e in q['extra']]); print('conv',q['conv']); print('pKa',-np.log10(q['Ka'])); print('KH',q['KH'])
    SP={k:k for k in LIQ}; sa=np.asarray(m.compute_stoich(p))[:22].copy()
    sq=np.array(q['st']); 
    for i in range(22):
        f=12.011 if i==21 else 1
        sq[i]*=f if i==21 else 1
        sq[i,q['cmps'].index('S_IC')]/=12.011; sq[i,q['cmps'].index('S_IN')]/=14.0067
    q['st']=sq.tolist(); stoich('adm1',q,sa,m,SP,1)
