"""Jacobian column by a species at exactly 0 beside the one at 1e-30 ... 1e-6: continuous (then the one at 0 is right) or a jump?"""
import warnings; warnings.simplefilter('ignore'); import sys,numpy as np,jax,jax.numpy as jnp,aquakin; TREE=aquakin.__file__.split('/')[-3]
def col(n,row,by,base=None,vs=(0.,1e-30,1e-20,1e-12,1e-9,1e-6)):
    m=aquakin.load_model(n); p=m.default_parameters(); c={k:jnp.asarray([v]) for k,v in m._condition_defaults.items()}; C=np.asarray(m.default_concentrations()).copy(); ix=m.species_index
    for k,v in(base or {}).items():
        if k=='*': C[:]=v
        else: C[ix[k]]=v
    J=jax.jit(jax.jacfwd(lambda C:m.dCdt(C,p,c,0))); f=jax.jit(lambda C:m.dCdt(C,p,c,0)); o=[]
    for v in vs: x=C.copy(); x[ix[by]]=v; o.append(float(J(jnp.asarray(x))[ix[row],ix[by]]))
    x=C.copy(); x[ix[by]]=0.; f0=np.asarray(f(jnp.asarray(x)))[ix[row]]; y=[]; 
    for h in(1e-9,1e-6,1e-4): x[ix[by]]=h; y.append((float(np.asarray(f(jnp.asarray(x)))[ix[row]])-f0)/h)
    print(f'{TREE} {n} {row} by {by} {base or ""}: J at {vs}: {[f"{q:.4g}" for q in o]} | differences from 0 with h 1e-9, 1e-6, 1e-4: {[f"{q:.4g}" for q in y]}',flush=True)
if __name__=='__main__':
    col('asm2d','XTSS','XPAO'); col('asm2d','XTSS','XPAO',{'XPP':0.,'XPHA':0.}); col('asm3_biop','XTSS','XPAO'); col('asm3_biop','XTSS','XPAO',{'XPP':0.,'XPHA':0.} ); col('asm2d_tud','XGLY','XPAO'); col('asm2d_chemp','XTSS','X_FeOH3',{'*':0.})
    N={'XB_H':0.,'XB_AOB':0.,'XB_NOB':0.}
    for r,b in(('SNH','XB_H'),('SNH','XB_AOB'),('SNH','XB_NOB'),('SNO2','XB_NOB'),('XB_NOB','XB_NOB'),('XB_H','XB_H'),('XB_AOB','XB_AOB')): col('asmn_n2o',r,b,N)
    col('precipitation_struvite_calcite','S_Ca','S_PO4'); col('precipitation_struvite_calcite','S_Mg','S_Ca'); col('precipitation_metal_phosphate','S_Fe3','S_PO4'); col('precipitation_metal_phosphate_equilibrium','S_Fe3','S_Fe3',{'*':0.}); col('wats_sewer','S_B','X_S1',{'*':0.})
