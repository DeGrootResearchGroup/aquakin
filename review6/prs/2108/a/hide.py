"""What else the scale can hide. Same tank, M in ordinary units (1), the missed late term M' -= .2 X M, beside: a big neighbour; a fast (stiff) neighbour; time counted in seconds late in a run; a big output; several missed terms, cancelling ones; terms on for a moment, at the start or the end. RIGHT: dense."""
from trace_ import *
import dataclasses
CY=IntegratorConfig(colored_jacobian=True); DN=IntegratorConfig(colored_jacobian=False)
X,M,Sx=(ix[s] for s in'XMS')
def mk(term,cond=None,V=100.,extra=None,inits=None,t0=0.):
    class U(CSTRUnit):
        def rhs(self,t,state,inputs,params,signals=None):
            d=super().rhs(t,state,inputs,params,signals); return term(t-t0,state,d)
    p=Plant('w',time_unit='d'); p.add_unit(U('a',m,volume=V,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('f',InfluentSeries.constant(m,{'X':1.,'M':1.,'S':.3},Q=20.*V/100),to='a.in')
    if extra: extra(p)
    return p
on=lambda t,a=5.,b=1e9:jnp.where((t>a)&(t<b),1.,0.)
def big(C):
    def e(p): p.add_unit(CSTRUnit('big',m,volume=10.,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('g',InfluentSeries.constant(m,{'X':C,'M':C,'S':C},Q=20.),to='big.in')
    return e
def go(lab,build,out=None,T=8.,t0=0.,y=None,rt=1e-8,**kw):
    out=out or (lambda p,s:s[M]); R=[]
    for ic in(CY,DN):
        p=build(); q=p.default_parameters(); y0=p.initial_state(); y0=y0 if y is None else y(y0)
        def f(z): return out(p,p.solve((t0,t0+T),jnp.array([t0+T]),params=z,y0=y0,rtol=rt,atol=rt*1e-1,integrator=ic,**kw).state[-1])
        with collect_warnings() as w: g=np.asarray(jax.grad(f)(q)); jax.effects_barrier()
        if ic is CY: b=p._colored._adjoint_builder; st='coloured' if b and b[2] else 'DENSE '+str(b and b[1:])+str([e['message'][:90] for e in w][:1])
        R.append((g,[e['message'] for e in w if 'sparsity pattern' in e['message']]))
    (c,w),(d,_)=R; e=np.abs(c-d); rel=np.where(np.abs(d)>1e-14*np.abs(d).max(),e/np.maximum(np.abs(d),1e-300),0); i=int(rel.argmax()); W=[x.split('sets ')[1][:60]+' '+x.split('mismatch')[1][:16] for x in w]
    print(f"{TREE} {lab:46} worst over largest {e.max()/np.abs(d).max():.1e}; worst single {p.parameter_names()[i]} got {c[i]:.6g} right {d[i]:.6g} | {st} {W}{'   <<<< SILENT' if rel.max()>1e-5 and not w else ('  <<< wrong after repair' if rel.max()>1e-5 else '')}",flush=True)
up=lambda k=.2,a=5.,b=1e9:(lambda t,s,d:d.at[M].add(-k*on(t,a,b)*s[X]*s[M]))
C={}
C['plain']=lambda l:go(l,lambda:mk(up()))
for B in(1e6,1e9,1e12): C[f'neighbour at {B:g}, output M']=lambda l,B=B:go(l,lambda:mk(up(),extra=big(B)))
for B in(1e6,1e10): C[f'neighbour at {B:g}, output M + neighbour']=lambda l,B=B:go(l,lambda:mk(up(),extra=big(B)),out=lambda p,s:s[M]+s[p._state_layout['big'][0]])
C['tiny coefficient 1e-6']=lambda l:go(l,lambda:mk(up(1e-6))); C['tiny coefficient 1e-9']=lambda l:go(l,lambda:mk(up(1e-9))); C['tiny coefficient 1e-11']=lambda l:go(l,lambda:mk(up(1e-11)))
C['fast S (1e8/d) beside, S sees M']=lambda l:go(l,lambda:mk(lambda t,s,d:up()(t,s,d).at[Sx].add(-1e8*(s[Sx]-s[M]))))
C['output on fast S that follows M']=lambda l:go(l,lambda:mk(lambda t,s,d:up()(t,s,d).at[Sx].add(-1e8*(s[Sx]-s[M]))),out=lambda p,s:s[Sx])
C['three missed terms']=lambda l:go(l,lambda:mk(lambda t,s,d:d.at[M].add(-.2*on(t)*s[X]*s[M]).at[Sx].add(.1*on(t)*s[X]).at[X].add(-.05*on(t)*s[M])))
C['two that cancel in M (X and S)']=lambda l:go(l,lambda:mk(lambda t,s,d:d.at[M].add(on(t)*(.2*s[X]-.2*s[Sx]))))
C['on for the first 0.01 d after t=.5']=lambda l:go(l,lambda:mk(up(20.,.5,.51)))
C['on in the last 0.001 d']=lambda l:go(l,lambda:mk(up(20.,7.999)))
C['pulse of 1e-5 d']=lambda l:go(l,lambda:mk(up(2e4,5.,5.00001)),integrator_=None) if 0 else go(l,lambda:mk(up(200.,5.,5.0001)))
for t0 in(1e4,1e8): C[f'clock at {t0:g}']=lambda l,t0=t0:go(l,lambda:mk(up(),t0=t0),t0=t0)
C['time enters (ramp of day 5), clock 1e8']=lambda l:go(l,lambda:mk(lambda t,s,d:d.at[M].add(-.2*jnp.clip(t-5,0,1)*s[X]*s[M]),t0=1e8),t0=1e8)
C['volume 1e8']=lambda l:go(l,lambda:mk(up(),V=1e8))
C['X tiny 1e-10, term .2e10 X M']=lambda l:go(l,lambda:mk(up(.2e10)),y=lambda y:y.at[X].set(1e-10))
if __name__=='__main__':
    for n,f in C.items():
        if len(sys.argv)>1 and not any(a in n for a in sys.argv[1:]): continue
        try: f(n)
        except Exception as e: print(TREE,n,type(e).__name__,str(e)[:200],flush=True)
