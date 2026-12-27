from edge import *
from aquakin.plant.signal_bus import *
import dataclasses, functools
which=sys.argv[1:] 
class Thru(StatelessUnit):
    input_ports=property(lambda s:['in']); output_ports=property(lambda s:['out'])
    def __init__(s,f,name='u',lazy=False):
        s.name=name; s.model=A; s.f=f
        if lazy: s.coupling_pattern=None
    def compute_outputs(s,t,state,inputs,params,signals=None):
        i=inputs['in']; return {'out':s.f(t,i)}
    def flow_outputs(s,q,params,ctx=None): return {'out':q['in']}
def cb(t,i):
    @jax.custom_jvp
    def g(c): return jax.pure_callback(lambda c:np.asarray(c)*.9,jax.ShapeDtypeStruct(i.C.shape,i.C.dtype),c)
    @g.defjvp
    def _(p,d): return g(p[0]),.9*d[0]
    return i.with_C(g(i.C))
def wl(t,i): return i.with_C(jax.lax.while_loop(lambda s:s[0]<3,lambda s:(s[0]+1,s[1]*.97),(0,i.C))[1])
def fl(t,i): return i.with_C(jax.lax.fori_loop(0,3,lambda k,c:c*.97,i.C))
def nl(t,i): # implicit equation by lax.custom_root
    f=lambda x:x+x**3/(1+i.C[1]**2)-i.C; return i.with_C(jax.lax.custom_root(f,i.C,lambda f,x0:functools.reduce(lambda x,_:x-f(x)/(1+3*x*x/(1+i.C[1]**2)),range(12),x0),lambda g,y:jnp.linalg.solve(jax.jacobian(g)(y),y)))
def ei(t,i): 
    w,v=jnp.linalg.eigh(jnp.eye(3)+jnp.outer(i.C[:3],i.C[:3])*1e-6); return i.with_C(i.C*(1-1e-3*w[0]))
def br_static(t,i): return i.with_C(i.C*(.9 if i.C.shape[0]>5 else 1.))
def br_val(t,i): return i.with_C(i.C*.9) if float(i.C[1])>1 else i
def npy(t,i): return i.with_C(np.asarray(i.C)*.9)
def rt(t,i): return i.with_C(i.C*jnp.where(t>.2,.8,1.))
def rt_if(t,i): return i.with_C(i.C*(.8 if t>.2 else 1.))
def fallbk(t,i):
    try: v=float(i.C[1]); return i.with_C(i.C*.9)
    except jax.errors.ConcretizationTypeError: return i.with_C(i.C*.9)
def hidden(t,i): return i.with_C(i.C.at[7].add(jnp.where(i.C[1]>1e5,i.C[1]*.01,0.)))
def dbg(t,i): jax.debug.callback(lambda x:None,i.C[0]); return i.with_C(i.C*.9)
def srt(t,i): return i.with_C(i.C*(1-1e-3*jnp.sort(i.C)[0]/(1+jnp.max(i.C))))
def fft(t,i): return i.with_C(i.C*(1-1e-6*jnp.abs(jnp.fft.fft(i.C)[0])))
def interp(t,i): return i.with_C(i.C*jnp.interp(t,jnp.array([0.,.2,.5]),jnp.array([1.,.9,.7])))
import equinox as eqx
def erri(t,i): return i.with_C(eqx.error_if(i.C,jnp.any(jnp.isnan(i.C)),'nan')*.9)
U=dict(callback=cb,while_loop=wl,fori=fl,custom_root=nl,eigh=ei,static_branch=br_static,value_branch=br_val,numpy=npy,reads_t=rt,if_on_t=rt_if,try_float=fallbk,hidden=hidden,debug=dbg,sort=srt,fft=fft,interp=interp,eqx_error=erri)
class Kin(Thru):
    "a stateful unit that is not CouplingAware: a lag"
for n,f in U.items():
    if which and n not in which: continue
    go(f'{n:14} pattern',lambda:chk(two(Thru(f)))); p=two(Thru(f)); go(f'{n:14} solve',lambda:sol(p)); 
    if n in('callback','custom_root','while_loop','eigh','hidden','reads_t','eqx_error','try_float'): go(f'{n:14} grad',lambda:gr(p))
    jax.clear_caches()
