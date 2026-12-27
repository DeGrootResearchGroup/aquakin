exec(open("1966/pre.py").read()); print(aquakin.__file__)
from aquakin.plant.bsm import bsm2_asm1_model
bm=bsm2_asm1_model()
for nm,m in (("bsm2_asm1_model",bm),("asm1 set bsm",bs()),("plain asm1",plain)):
    for T in (None,283.15,288.15,293.15):
        r,w,_=rec(lambda:ssn(b1(m,T))); print(nm,"T",T,"steady tank5 SNH",r if isinstance(r,Exception) else round(r,4),"warns",len(w),flush=True)
    r,w,_=rec(lambda:ssn(b1(m),params=m.default_parameters())); print(nm,"params=default",r,"warns",len(w))
    r,w,_=rec(lambda:ssn(b1(m,closed=True))); print(nm,"closed loop",r,"warns",len(w))
for m,T in ((bm,None),(plain,None),(bs(),288.15)):
    r,w,_=rec(lambda:b1(m,T).solve((0.,150.),jnp.array([0.,150.]))); print("solve 150 d",m.name,T,snh(r) if not isinstance(r,Exception) else r,len(w))
# by hand: nitrifier growth rate in tank at T
def mu(p):
    m=p.units["tank5"].model; q=p.default_parameters(); y=p.initial_state(); n=list(m.reactions) if hasattr(m,"reactions") else []; return p.units["tank5"].conditions, float(q[p.parameter_index(m.name+".muA")])
for m in (bm,bs(),plain): print(m.name,m.parameter_set,mu(b1(m)),[(m.parameters[i],float(t),float(r)) for i,t,r,c in m.temperature_corrections][:3])
