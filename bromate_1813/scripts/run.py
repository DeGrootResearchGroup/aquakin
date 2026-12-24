import sys,time,json,importlib.util
import numpy as np, jax.numpy as jnp, aquakin
spec=importlib.util.spec_from_file_location('v','../../tests/validation/test_ozone_bromate_published.py'); v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
tag=sys.argv[1]; m=aquakin.load_model_from_file(f'../yaml/{tag}.yaml'); ix=m.species_index
has='Br_sink' in m.conditions_required
RAD=[s for s in ('OH','CO3rad','Br','BrO','BrO2','BrOH','Br2r') if s in ix]
def solve(C0,pH,scav,t,params,sink=0.,rtol=1e-7):
    kw=dict(pH=pH,OH_scavenging=scav); 
    if has: kw['Br_sink']=sink
    atol=m.atol({s:1e-21 for s in RAD},default=1e-14)
    r=aquakin.BatchReactor(m,aquakin.SpatialConditions.uniform(**kw),settings=aquakin.SolverSettings(rtol=rtol,atol=atol))
    return r.solve(jnp.asarray(C0),params=params,t_span=(0.,float(t[-1])),t_eval=jnp.asarray(t))
def start(**k):
    C=np.zeros(m.n_species)
    for s,x in k.items(): C[ix[{'Br':'Br-'}.get(s,s)]]=x
    return C
out={'tag':tag}; T0=time.time()
def exposure_run(o3_mg,br_mg,ct_pts,scav,CT,sink=0.,pH=8.,tend=3*3600.):
    p=m.parameter_values({'pKa_HOBr':9.0}); C0=start(O3=o3_mg/48e3,Br=br_mg/79904.,C_T=CT)
    t=np.concatenate([[0.],np.geomspace(1e-2,tend,1500)])
    sol=solve(C0,pH,scav,t,p,sink); C=np.asarray(sol.C).reshape(len(t),-1)
    o=C[:,ix['O3']]*48e3; ct=np.concatenate([[0],np.cumsum(.5*(o[1:]+o[:-1])*np.diff(t)/60)])
    brt=sum(C[:,ix[s]]*n for s,n in dict(zip(['Br-','HOBr','BrO2-','BrO3-']+[r for r in RAD if r.startswith('Br')],[1]*4+[2 if r=='Br2r' else 1 for r in RAD if r.startswith('Br')])).items())
    assert abs(brt/brt[0]-1).max()<1e-5,(brt.min(),brt.max())
    assert ct[-1]>max(ct_pts)
    return np.interp(ct_pts,ct,C[:,ix['BrO3-']]*127900*1e3), np.interp(ct_pts,ct,C[:,ix['HOBr']]*1e6), np.interp(ct_pts,ct,C[:,ix['OH']])
ks=[]
p0=m.default_parameters()
for pH,h,b,o,k in v.TABLE_I:
    tot=(h or b)*1e-3; C0=start(O3=o*1e-3,**({'HOBr':tot} if h else {'Br':tot}))
    t=np.linspace(0,20/(k*tot),1001); O=np.asarray(solve(C0,pH,v.SCAVENGED,t,p0).C).reshape(1001,-1)[:,ix['O3']]
    w=(O<.5*O[0])&(O>.05*O[0]); ks.append(-np.polyfit(t[w],np.log(O[w]),1)[0]/tot/k)
out['tableI']=ks
for nm,data,sc,CT in (('circles_sink',v.FIGURE_10,v.FIGURE_10_SCAVENGING,0.),('circles_CT',v.FIGURE_10,6e4,2.5e-3),('squares_CT',v.FIGURE_10_SQUARES,0.,2.5e-3),('squares_sink',v.FIGURE_10_SQUARES,v.SQUARES_SCAVENGING,0.)):
    x,y=np.array(data).T; b,h,_=exposure_run(2.,1.,x,sc,CT); out[nm]=(b/y).tolist()
for key,data,s in (('haag_BrO3',v.HAAG_FIGURE_4_BROMATE,'BrO3-'),('haag_HOBr',v.HAAG_FIGURE_4_HOBR,'HOBr')):
    x,y=np.array(data).T; t=np.concatenate([[0],x*60])
    out[key]=(np.asarray(solve(start(O3=390e-6,HOBr=290e-6),6.5,v.SCAVENGED,t,p0).C).reshape(len(t),-1)[1:,ix[s]]*1e6/y).tolist()
P=[(.22,2.,2.28,5),(1.79,2.,2.98,56),(2.03,3.5,5.85,141),(3.33,3.5,5.45,120)]
for scav in (0.,4.8e4):
    for sink in ((0.,2e3,1e4) if has and tag!='b94' else (0.,)):
        R=[exposure_run(o,b,[ct],scav,2.5e-3,sink) for b,o,ct,_ in P]
        out[f'pilot_scav{scav:g}_sink{sink:g}']=[float(r[0][0]) for r in R]; out[f'pilotHOBr_{scav:g}_{sink:g}']=[float(r[1][0]) for r in R]
R=[exposure_run(o,b,[ct],1e12,0.) for b,o,ct,_ in P]; out['pilot_ozone_only']=[float(r[0][0]) for r in R]
out['sec']=time.time()-T0
json.dump(out,open(f'../results/out_{tag}.json','w'),default=float); print(tag,'done',round(out['sec']))
