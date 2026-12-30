"""Plant-side clips and ties at exactly 0: Jacobian there against one-sided differences from above. Interfaces, splitters, clarifier, controller, storage; kernels."""
import warnings; warnings.simplefilter('ignore'); import sys,numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin.plant import *; TREE=aquakin.__file__.split('/')[-3]
A,D=aquakin.load_model('asm1'),aquakin.load_model('adm1')
def jac(lab,f,x,names_in,names_out,scale=None):
    x=np.asarray(x,float); J=np.asarray(jax.jacfwd(f)(jnp.asarray(x))); Jr=np.asarray(jax.jacrev(f)(jnp.asarray(x))); f0=np.asarray(f(jnp.asarray(x))); bad=[]
    for i in np.flatnonzero(x==0.):
        s=1. if scale is None else scale[i]; d=[]
        for h in(1e-5*s,1e-6*s): y=x.copy(); y[i]=h; d.append((np.asarray(f(jnp.asarray(y)))-f0)/h)
        e=np.abs(J[:,i]-d[1])-10*np.abs(d[0]-d[1])-1e-6*np.abs(d[1]).max()-1e-6; 
        for k in np.flatnonzero(e>0): bad.append((e[k],f'{names_out[k]} by {names_in[i]}: {J[k,i]:.4g} right {d[1][k]:.4g}'))
    print(f'{TREE} {lab}: wrong {len(bad)} {[b for _,b in sorted(bad,reverse=True)[:7]]} fwd-rev {np.abs(J-Jr).max():.0e}',flush=True)
F=dict(SI=30.,SS=5.,XI=1500.,XS=8000.,XB_H=9000.,XB_A=400.,XP=700.,SO=0.,SNO=0.,SNH=30.,SND=1.,XND=300.,SALK=7.)
T1,T2=ASM1toADM1(A,D),ADM1toASM1(D,A) if 'ADM1toASM1' in globals() else None
c=lambda **k:[{**F,**k}[s] for s in A.species]
for lab,k in(('normal sludge, SO=SNO=0',{}),('no nitrifiers',dict(XB_A=0.)),('no nitrifiers, SS=0',dict(XB_A=0.,SS=0.)),('no SS, SND, XND',dict(SS=0.,SND=0.,XND=0.)),('primary sludge: only XS XI',dict(XB_H=0.,XB_A=0.,XP=0.,SS=0.)),('nitrate 5, no SS',dict(SNO=5.,SS=0.)),('all 0',{s:0. for s in F})): jac('ASM1toADM1 '+lab,lambda x:T1.translate(x,7.),c(**k),A.species,D.species)
y=np.asarray(D.default_concentrations()); 
if T2:
    for lab,z in(('default',[]),('no biomass',[s for s in D.species if s.startswith('X_') and s not in('X_c','X_I')]),('no S_fa S_va S_bu',['S_fa','S_va','S_bu']),('all 0',D.species)): x=y.copy(); x[[D.species_index[s] for s in z]]=0.; jac('ADM1toASM1 '+lab,lambda x:T2.translate(x,7.),x,D.species,A.species,scale=np.maximum(y,1e-3))
