"""Largest mismatch of the reverse check where the pattern is right, over options."""
import vjp,sys; from fa import *; vjp.patch(record=True)
def R(lab,c,**k):
    vjp.REC.clear()
    try: go(c,**k)
    except Exception as e: print(TREE,lab,type(e).__name__,str(e)[:200],flush=True); return
    A=np.array(vjp.REC); nm=lambda v:colored._state_label(LAST[0],int(v)); 
    print(TREE,'##',lab,'| stages',len(A),'| '+' | '.join(f"{t}: {A[:,2*h].max():.1e} {nm(A[A[:,2*h].argmax(),2*h+1])}" for h,t in enumerate(('J terms','+1e-4 kappa/dt','+kappa/dt','+system'))),f"| at the first: kappa {A[A[:,0].argmax(),8]:.1e} of {A[A[:,0].argmax(),9]:.1e}, dt {A[A[:,0].argmax(),10]:.1e}",'nan' if np.isnan(A).any() else '',flush=True); jax.clear_caches()
w=sys.argv[1]
if w=='opts':
    for c in sys.argv[2:]:
        for l,k in(('order 5',dict(order=5)),('rtol 1e-3',dict(rtol=1e-3)),('rtol 1e-9',dict(rtol=1e-9)),('low memory',dict(low=True)),('states at 0',dict(zero=True)),('t0 1e6',dict(t0=1e6)),('state x1e-6',dict(scale=1e-6)),('state x1e3',dict(scale=1e3)),('one output',dict(out=0))): R(f'{c} {l}',c,**k)
if w=='plants':
    for c in sys.argv[2:]: R(c,c)
if w=='cont':
    p,y,_=make('digester'); y=p.initial_state(); s=p.solve((0.,3.),jnp.array([3.]),y0=y); R('digester continued',"digester",p=p,y0=s.state[-1],t0=3.)

if w=='storm':
    import aquakin.plant.influent as I
    for b in(True,False):
        p=b1.build_bsm1_closed_loop(sensors='benchmark'); m=p.units['tank1'].model; p.add_influent('feed',I.load_bsm1_influent('storm',m)); y=bsm.bsm1_warm_start(p); R(f'bsm1 closed storm sensors, {"one output" if b else "all"}, rtol 1e-4','',p=p,y0=y,rtol=1e-4,out=p._state_layout['tank5'][0]+m.species_index['SNH'] if b else 'sum')

if w=='one':
    for c in sys.argv[2:]:
        for i in(0,1,2,5): R(f'{c} output state {i}',c,out=i)
