exec(open("2062/n/h.py").read())
from aquakin.plant.bsm import build_bsm1
exec(open("2062/n/cure.py").read())
shares=[]
def both(*a):
    v=(round(OLDN(*a),3),round(curef("clock")(*a),3),round(band(*a),3)); print("   shares now/cure/band",v); return v[0]
nn._rests_on_spacing=both
def cs(do=None,V=500.,kla=120.): return CSTRUnit("r",m,V,["in"],aeration=Aeration(species=ox(m),stripped=S1,**({"do_setpoint":do} if do else {"kla":kla})),conditions=Cc)
def scan(tag,p,T,ns,w=None):
    b=p.solve((0,T),t_eval=jnp.linspace(0,T,int(T)+1),balance=True); R=ev(p,b,w).carbon.direct_n2o
    for n in ns: s=p.solve((0,T),t_eval=jnp.linspace(0,T,n)); ln(f"{tag} {n-1} saves in {T} d",ev(p,s,w),R)
for do in (None,2.):
    p=Plant("p",time_unit="d"); p.add_unit(cs(do)); fd(p,"r.in",Q=1000.,osc=.5); scan(f"CSTR DO control {do}",p,3.,(4,13,25,73,289),(1.,3.))
k=aquakin.load_model("asm3_2step_n2o_nhx")
for do in (2.,None):
    a=Aeration(species="SO2",stripped=S1,**({"do_setpoint":2.} if do else {"kla":120.})); p=build_bsm1(k,aeration={f"tank{i}":a for i in (3,4,5)})
    tt=np.linspace(0,4,385); C=np.tile(np.asarray(k.concentrations(feed(k),base="zero")),(385,1)); q=18446*(1+.5*np.sin(2*np.pi*tt)); C[:,k.species_index[[x for x in ("SNH4","SNH") if x in k.species_index][0]]]*=1+.4*np.sin(2*np.pi*tt)
    p.add_influent("feed",InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(q),C=jnp.asarray(C),model=k)); scan(f"diurnal BSM1 DO {do}",p,4.,(5,17,49,97,385),(1.,4.))
