"""Repeat time of searches from late and early starts (8 samples, 0-7200, spacing 10)."""
src=open('timing.py').read().split("m,r,C=oz()")[0].replace("case=sys.argv[1]","case='x'"); exec(src); m,r,C=oz()
import time
for c in ('D','A','E','modified_E'):
    for n,s in (('late',7200-10*np.arange(7,-1,-1.)),('early',10.*np.arange(8.))):
        f=lambda: aquakin.optimize_experiment(r,E(C,s,**ob),fr,criterion=c,time_bounds=(0.,7200.),min_spacing=10.)
        f(); T=[]
        for _ in range(3): a=time.perf_counter(); z=f(); T.append(time.perf_counter()-a)
        print(f"{tag} {c:10} {n:5} {min(T):.2f} s  value {z.value:.5g} {z.success}",flush=True)
