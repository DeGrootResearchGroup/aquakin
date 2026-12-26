"""A2O/ BSM1 as a python user writes it: explicit particulate_species, no tss_factors."""
import sys,warnings,yaml,time,numpy as np,aquakin
from aquakin.plant import build_a2o,a2o_influent
from aquakin.plant.bsm.bsm1 import build_bsm1
from aquakin.plant._constants import with_lumped_tss
which,name=sys.argv[1:3]; m=aquakin.load_model(name)
if which=='a2o':
    p=build_a2o(m); p.add_influent('feed',a2o_influent(m))
else:
    p=build_bsm1(m)
    if name.startswith('asm3'):
        feed=dict(SI=30.,SS=69.5,XI=51.2,XS=202.3,XH=28.2,SNH4=31.6+6.95+10.6,SALK=.007 if 'kmol' in m.species_units.get('SALK','') else 7.)
        p.add_influent('feed',m.influent(with_lumped_tss(m,feed),Q=18446.),to=[x for x in p.dangling_inputs()][0] if hasattr(p,'dangling_inputs') else 'mixer.fresh')
s=yaml.safe_load(p.to_spec()) if isinstance(p.to_spec(),str) else p.to_spec()
c=[k for k,u in s['units'].items() if u['kind']=='clarifier'][0]
print(which,name,'builder factors',{k:round(v,3) for k,v in s['units'][c]['tss_factors'].items()},'per_model_unit',s['units'][c].get('tss_factors_per_model_unit'))
bad=yaml.safe_load(yaml.safe_dump(s)); [bad['units'][c].pop(k,None) for k in('tss_factors','tss_factors_per_model_unit')]
# the right answer by a second route: the TSS state alone settles the sludge (factor 1 on it, 0 on the rest)
alt=yaml.safe_load(yaml.safe_dump(bad)); st=m.lumped_tss if isinstance(getattr(m,'lumped_tss',None),str) else ('XTSS' if 'XTSS' in m.species else 'XSS')
alt['units'][c]['tss_factors']={k:(1. if k==st else 0.) for k in s['units'][c]['particulate_species']}
for lab,d in(('builder',s),('state only',alt),('no tss_factors',bad)):
    t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); q=aquakin.Plant.from_spec(d); ch=q.check(); r=q.solve((0.,100.),t_eval=np.array([100.]))
    try: un=q.check_units()
    except Exception as x: un=repr(x)[:80]
    ef=q.stream(r,'effluent'); tk=[u for u in q.units if type(q.units[u]).__name__=='CSTRUnit'][-1]
    nh='SNH4'
    print(f'{lab:15}','eff',st,round(float(ef.C_named(st)[-1]),2),'NH4',round(float(ef.C_named(nh)[-1]),3),'| MLSS',round(float(r.C_named(tk,st)[-1])),'| check ok',ch.ok,[str(x)[:120] for x in getattr(ch,'warnings',[])],'units',str(un)[:150].replace('\n',' '),'warn',[str(x.message)[:100] for x in w],round(time.time()-t0),'s',flush=True)
