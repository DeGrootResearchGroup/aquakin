"""Starts where the criterion is not finite: every sample at 0, or one sample for two rate constants."""
src=open('timing.py').read().split("m,r,C=oz()")[0].replace("case=sys.argv[1]","case='x'"); exec(src); m,r,C=oz()
for c in ('D','A','E','modified_E'):
    for n,s,g in (('all at 0',np.zeros(6),0.),('two at 0, rest 1e-9',np.r_[0,0,1e-9*np.arange(1,5)],0.),('one sample',np.array([50.]),0.),('one of 6 useful',np.r_[np.zeros(5),100.],0.),('good start',np.linspace(5,600,6),0.)):
        try:
            z=aquakin.optimize_experiment(r,E(C,s,**ob),fr,criterion=c,time_bounds=(0.,7200.),min_spacing=g); print(f"{tag} {c:10} {n:20} {z.value:.6g} {z.success} {z.message} {np.round(z.experiments[0].t_obs,2).tolist()}",flush=True)
        except Exception as e: print(tag,c,n,type(e).__name__,str(e)[:110],flush=True)
