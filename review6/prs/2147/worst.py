"""Rounds when the start tells almost nothing, so the threshold for another round (1e-3 of the START's value) is tiny."""
src=open('timing.py').read().split("m,r,C=oz()")[0].replace("case=sys.argv[1]","case='x'"); exec(src); m,r,C=oz()
src2=open('disc.py').read().split("LOG={}")[1].split("cases={")[0].split("DI._slsqp_design=wrap")[1]; B=None; E=aquakin.Experiment; exec(src2)
V=[]; C=jnp.array([50.,15.,1000.])
_ms2=getattr(ED,'_moved_samples',None)
if _ms2:
    def ms3(x,l,w): V.append(float(LASTV(x)[0])); return _ms2(x,l,w)
    ED._moved_samples=ms3
_o2=ED._slsqp_design
def w3(vg,*a): global LASTV; LASTV=vg; return _o2(vg,*a)
ED._slsqp_design=w3; DI._slsqp_design=w3
def go(n,f):
    N.update(batch=0,ev=0,search=0,rounds=0,tev=0.); V.clear(); s=time.perf_counter()
    try: z=f(); print(f'{tag} {n:44} start {z.initial_value:.3g} end {z.value:.6g} {z.success} {time.perf_counter()-s:.0f}s ev {N["ev"]} rounds {N["rounds"]} searches {N["search"]} batches {N["batch"]} values',[f'{v:.7g}' for v in V],flush=True)
    except Exception as e: print(tag,n,type(e).__name__,str(e)[:150],flush=True)
late=lambda k,g,e:e-g*np.arange(k-1,-1,-1.)
for k in (4,8,12):
    go(f'discrimination {k} late, 0-60 gap .3',lambda:aquakin.optimize_discrimination(A,Bm,E(jnp.array([20.,0.]),late(k,.3,60.),sigma=.3),design=aquakin.DesignConfig(time_bounds=(0.,60.),min_spacing=.3)))
for c in ('E','A','modified_E','D'):
    go(f'{c} 8 late, 0-7200',lambda:aquakin.optimize_experiment(r,E(C,late(8,10.,7200.),**ob),fr,criterion=c,time_bounds=(0.,7200.),min_spacing=10.))
    go(f'{c} 8 early, 0-7200',lambda:aquakin.optimize_experiment(r,E(C,10.*np.arange(8.),**ob),fr,criterion=c,time_bounds=(0.,7200.),min_spacing=10.))
go('D 12 early+late, no gap',lambda:aquakin.optimize_experiment(r,E(C,np.r_[np.arange(6)*1e-3,7200-np.arange(6)[::-1]*1e-3],**ob),fr,time_bounds=(0.,7200.)))
