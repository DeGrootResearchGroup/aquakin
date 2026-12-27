import os; from aquakin.integrate import pattern_miss as _P; _P.PATTERN_MISMATCH=float(os.environ.get('PM','1e-9'))
STEP=int(os.environ.get('STEP','1'))
"""False alarms: every state as the output in turn (one program), RIGHT pattern; which outputs warn, and does the coloured gradient equal the dense one there?"""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/prs/lfg')
from plants import *; from aquakin import *; from aquakin.plant import colored; from aquakin.utils.run_warnings import collect_warnings
def split3():
    "a thickener whose underflow and overflow are each split in three (ratios .1 .2 .7) and brought together again: many flows that cancel only to rounding"
    a=aquakin.load_model('asm1'); p=Plant('w',time_unit='d'); p.add_unit(tank('a',a,ports=('in','rec'),aer=Aeration(kla=120.))); p.add_unit(IdealThickener('th',a,target_tss_percent=7.)); 
    p.connect('a','th'); p.add_unit(tank('b',a,ports=tuple(f'{o}{i}' for o in'uo' for i in range(3)),v=70.))
    for o,e in(('u','underflow'),('o','overflow')):
        p.add_unit(RatioSplitter('s'+o,a,{'x0':.1,'x1':.2,'x2':.7})); p.connect('th.'+e,'s'+o)
        for i in range(3): p.connect(f's{o}.x{i}',f'b.{o}{i}')
    p.add_unit(RatioSplitter('r',a,{'out':.63,'back':.37})); p.connect('b','r'); p.connect('r.back','a.rec'); p.add_influent('feed',a.influent(F,Q=1000.),to='a.in'); return p
def storm():
    import aquakin.plant.influent as I
    p=b1.build_bsm1_closed_loop(sensors='benchmark'); p.add_influent('feed',I.load_bsm1_influent('storm',p.units['tank1'].model)); return p,bsm.bsm1_warm_start(p)
def get(c):
    if c=='split3': p=split3(); return p,p.initial_state()
    if c=='storm': return storm()
    p,y,_=make(c); return p,(p.initial_state() if y is None else y)
def go(c,rt=1e-6,order=3,low=False,T=.5,dense=False,scale=1.,noise=False):
    p,y=get(c); q=p.default_parameters(); y=jnp.asarray(y)*scale; te=jnp.array([T/2,T]); t0=time.time(); n=y.size
    if noise: y=y*jnp.asarray(np.random.default_rng(3).uniform(.3,3.,n))
    G={}
    for col in((True,False) if dense else (True,)):
        if col: p._colored.adjoint_jacobian_builder(0.,rt,rt*1e-2,y0=y); ok=p._colored._adjoint_builder[2]
        G[col]=jax.jit(jax.grad(lambda z,w,col=col:jnp.sum(w*p.solve((0.,T),te,params=z,y0=y,rtol=rt,atol=rt*1e-2*scale,integrator=IntegratorConfig(order=order,colored_jacobian=col),diff=DifferentiationConfig(adjoint_low_memory=low)).state[-1])))
    bad=[]; ro=0.
    for i in range(0,n,STEP):
        w=jnp.zeros(n).at[i].set(1.)
        with collect_warnings() as W: g=np.asarray(G[True](q,w)); jax.effects_barrier()
        m=[e['message'] for e in W if 'sparsity pattern' in e['message']]
        if m: bad.append((colored._state_label(p,i),m[0][66:125]))
        if dense: d=np.asarray(G[False](q,w)); ro=max(ro,np.max(abs(g-d))/max(np.max(abs(d)),1e-300))
    print(f"{TREE} {c} rtol {rt:g} order {order}{' low' if low else ''}{f' x{scale:g}' if scale!=1 else ''}{' mixed start' if noise else ''} n {n} coloured {ok}: outputs that warn {len(bad)} {bad[:6]}{f' | worst against dense {ro:.1e}' if dense else ''} {time.time()-t0:.0f}s",flush=True); jax.clear_caches()
if __name__=='__main__':
    for a in sys.argv[1:]:
        c,*o=a.split(':'); k=eval('dict('+','.join(o)+')')
        try: go(c,**k)
        except Exception as e: print(TREE,a,type(e).__name__,str(e)[:250],flush=True)
