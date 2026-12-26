from common import *
d,miss=load(); print(miss,len(d)); print('COD/BOD',R_COD)
C=states(d); Q=d.gpm.values*1440*GAL; print('Q m3/d',Q.mean(), 'MGD',Q.mean()/MGD, d.gpm.mean()*1440/1e6)
print(dict(zip(model.species,C.mean(0).round(1))))
print('TSS model',float(derived_TSS(jnp.asarray(C),model).mean()),'meas',d.tss.mean(),'TKN',float(derived_TKN(jnp.asarray(C),model).mean()),1.45*d.nh3.mean())
print('BOD lb/d',(d.bod*d.gpm).mean()*1440/1e6*8.345,'NH3 lb/d',(d.nh3*d.gpm).mean()*1440/1e6*8.345)
print(d.groupby(d.index.hour)[['gpm','nh3','bod','F']].mean().round(1).T.to_string()); print(d.groupby(d.index.date).mean().round(1))
print(AerationSystem(depth=4.27)); print(design_summary(kla=100.,volume=3407.,system=AerationSystem(depth=4.27)).report())
