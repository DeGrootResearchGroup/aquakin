"""first use inside jit / grad-of-jit / vmap / eval_shape, edits between solves, deepcopy, pickle"""
from edge import *
import pickle
pat=lambda p:(p._colored._wiring.sum() if getattr(p._colored,'_wiring',None) is not None else None, p._colored._root_finder and p._colored._root_finder[1:], p._colored._adjoint_builder and p._colored._adjoint_builder[1:3])
def dense(p):
    q=p.default_parameters(); y=p.initial_state(); return np.asarray(jax.grad(lambda z:jnp.sum(p.solve((0.,.5),t_eval=te,params=z,rtol=1e-6,atol=1e-4,integrator=IntegratorConfig(colored_jacobian=False)).state[-1]/(1+abs(y))))(q))
def f(p): 
    y=p.initial_state(); return lambda z:jnp.sum(p.solve((0.,.5),t_eval=te,params=z,rtol=1e-6,atol=1e-4,integrator=IC).state[-1]/(1+abs(y)))
def J1(): p=two(); return np.asarray(jax.jit(f(p))(p.default_parameters())),pat(p)
def J2(): p=two(); return np.asarray(jax.jit(jax.grad(f(p)))(p.default_parameters())).sum(),pat(p)
def J3(): p=two(); q=p.default_parameters(); return np.asarray(jax.vmap(f(p))(jnp.stack([q,q*1.01]))),pat(p)
def J4():
    p=two(); q=p.default_parameters()
    def g(z): p2=two(); return f(p2)(z)
    return np.asarray(jax.jit(g)(q)),'built inside jit'
def J5():
    p=two(); q=p.default_parameters()
    def g(z): p2=two(); return f(p2)(z)
    return np.asarray(jax.jit(jax.grad(g))(q)).sum(),'built inside jit, grad'
def J6(): 
    p=two(); q=p.default_parameters(); a=jax.jit(f(p))(q); b=f(p)(q); return float(a),float(b),pat(p)
def J7(): p=two(); q=p.default_parameters(); y=p.initial_state(); return np.asarray(jax.jit(lambda y0:p.solve((0.,.5),t_eval=te,params=q,y0=y0,integrator=IC,rtol=1e-6,atol=1e-4).state[-1].sum())(y)),pat(p)
def J8(): p=two(); p.initial_state(); p.default_parameters(); jax.jit(lambda x:p._colored._structural_plant_pattern().sum()+x)(1.); return 'pattern built inside jit',np.asarray(p._colored._wiring).sum()
for n,g in dict(jit=J1,jitgrad=J2,vmap=J3,built_in_jit=J4,built_in_jit_grad=J5,jit_then_plain=J6,jit_y0=J7,pattern_in_jit=J8).items(): go(n,g); jax.clear_caches()
def rel(a,b): return f'rel {np.max(abs(a-b))/np.max(abs(b)):.1e}'
def edited(ed):
    def r():
        p=two(); gr(p); a=pat(p); ed(p); g=gr(p); b=pat(p); d=dense(p); return a,b,rel(g,d)
    return r
def add_conn(p): 
    p.add_unit(tank('z',A)); p.connect('s.out','z')
def add_ctl(p):
    p.add_unit(ExpressionController('c',model=A,signal_name='k',law='clip(100+20*([SNH]-1),0,240)')); p.connect('b','c.'+p.units['c'].input_ports[0]); p.units['a'].aeration=Aeration(kla_signal='k')
def vol(p): p.units['a'].volume=900.
def ratio(p): p.units['s'].output_port_ratios={'out':1.,'back':0.}
def ratio2(p): p.units['s'].output_port_ratios={'out':.2,'back':.8}
def rewire(p): 
    c=[x for x in p.connections if x.to_port=='rec'][0]; p.connections.remove(c)
for n,e in dict(new_unit=add_conn,new_controller=add_ctl,volume=vol,ratio_to_zero=ratio,ratio=ratio2,aeration_new=lambda p:setattr(p.units['a'],'aeration',Aeration(kla=30.))).items(): go('edit '+n,edited(e)); jax.clear_caches()
def zero_first():
    p=two(); p.units['s'].output_port_ratios={'out':1.,'back':0.}; gr(p); a=pat(p); ratio2(p); g=gr(p); return a,pat(p),rel(g,dense(p))
go('recycle 0 then on',zero_first)
def dc(): 
    p=two(); gr(p); q=copy.deepcopy(p); a=gr(q); add_conn(q); gr(q); return a.sum(),gr(p).sum(),pat(p),pat(q)
go('deepcopy',dc)
def solved(): p=two(); s=p.solve((0.,.5),t_eval=te,integrator=IC); h=s.plant; return pat(p),gr(h).sum()
go('solution.plant',solved)
def sp():
    p=two(); q=Plant.from_spec(p.to_spec()); return gr(p).sum(),gr(q).sum()
go('spec',sp)
