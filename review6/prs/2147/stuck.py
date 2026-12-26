"""A and modified_E from samples all at the end: stops with success True; the same call from its own answer goes on."""
src=open('worst.py').read().split("for k in (4,8,12):")[0]; exec(src)
for c in ('A','modified_E','E'):
    o=lambda t0:aquakin.optimize_experiment(r,E(C,np.asarray(t0,float),**ob),fr,criterion=c,time_bounds=(0.,7200.),min_spacing=10.)
    z=o(late(8,10.,7200.)); a=[(float(z.value),z.success)]
    for _ in range(2): z=o(np.asarray(z.experiments[0].t_obs)); a.append((float(z.value),z.success))
    e=o(10.*np.arange(8.)); print(tag,c,'from the end, then from its own answer:',[(f'{v:.6g}',s) for v,s in a],'| from early samples',f'{e.value:.6g}',e.success,flush=True)
