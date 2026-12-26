"""Starts whose first design tells almost nothing: result, message, then the same call started from the returned design."""
src=open('disc.py').read().split("crits=(")[0]; exec(src)
import aquakin.integrate.experiment_design as ED
SC=[]
_w=DI._slsqp_design
def w2(vg,x0,scales,*a): SC.append(scales); return _w(vg,x0,scales,*a)
DI._slsqp_design=w2
for n,s0 in (('one sample, 0-10',[0.]),('three, 2-30, gap 1',[28.,29.,30.]),('four, 0-200, gap .2',[199.4,199.6,199.8,200.]),('four, .5-60, gap 2',[54.,56.,58.,60.])):
    k,w,gap,ib=cases[n]
    for c in ('buzzi_ferraris','hunter_reiner'):
        o=lambda t0:aquakin.optimize_discrimination(A,Bm,E(C,np.asarray(t0,float),sigma=.3),criterion=c,design=aquakin.DesignConfig(time_bounds=w,min_spacing=gap))
        z=o(s0); q=SC[-1] if isinstance(SC[-1],tuple) else (float('nan'),); z2=o(np.asarray(z.experiments[0].t_obs)); print(f'{tag} {n:22} {c[:6]} start value {z.initial_value:.3g} scale {q[0]:.3g} -> {z.value:.5g} {z.success} "{z.message[:36]}" t {np.round(np.asarray(z.experiments[0].t_obs),3).tolist()} | restarted from there: {z2.value:.5g} {z2.success}',flush=True)
