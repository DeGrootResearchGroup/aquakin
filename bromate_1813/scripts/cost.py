import sys; sys.argv=['x','a']; import time
src=open('run.py').read(); head=src.split("tag=sys.argv[1]")[0]; exec(head)
import jax
def case(tag,mode):
    m=aquakin.load_model_from_file(f'../yaml/{tag}.yaml'); ix=m.species_index
    kw=dict(pH=8.,OH_scavenging=0.); 
    if 'Br_sink' in m.conditions_required: kw['Br_sink']=0.
    rad=[s for s in ('OH','CO3rad','Br','BrO','BrO2','BrOH','Br2r') if s in ix]
    st={'default':{}, 'radical atol':dict(atol=m.atol({s:1e-20 for s in rad},default=1e-12)),'fine':dict(rtol=1e-9,atol=m.atol({s:1e-22 for s in rad},default=1e-16))}[mode]
    r=aquakin.BatchReactor(m,aquakin.SpatialConditions.uniform(**kw),settings=aquakin.SolverSettings(**st) if st else None) if st else aquakin.BatchReactor(m,aquakin.SpatialConditions.uniform(**kw))
    C=np.zeros(m.n_species)
    for s,x in {'O3':2/48e3,'Br-':1/79904,'C_T':2.5e-3}.items(): C[ix[s]]=x
    p=m.parameter_values({'pKa_HOBr':9.}); t=jnp.linspace(0,3600.,61)
    f=lambda: r.solve(jnp.asarray(C),params=p,t_span=(0.,3600.),t_eval=t)
    try:
        t0=time.time(); s=f(); jax.block_until_ready(s.C); c=time.time()-t0
        ts=[]
        for _ in range(8): t0=time.time(); jax.block_until_ready(f().C); ts.append(time.time()-t0)
        X=np.asarray(s.C).reshape(61,-1); st=getattr(s,'stats',None)
        n={k:int(np.max(np.asarray(v))) for k,v in st.items() if 'step' in k} if st else None
        extra={s_:'%.1e'%(X[5,ix[s_]]) for s_ in ('BrO2','BrO','Br') if s_ in ix}
        print(f'{tag:4s} {mode:13s} first {c:5.1f}s repeat {np.median(ts)*1e3:6.1f} ms steps {n} BrO3 {X[5,ix["BrO3-"]]*127.9e6:.3f} {X[-1,ix["BrO3-"]]*127.9e6:.3f} ug/L {extra}',flush=True)
    except Exception as e: print(tag,mode,'FAILED',type(e).__name__,str(e)[:120],flush=True)
for mode in ('default','radical atol','fine'):
    for tag in ('a','c01','b01','b98'): case(tag,mode)
