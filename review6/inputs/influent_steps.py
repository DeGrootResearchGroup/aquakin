"""Tank A->B (k=2/d) fed by a record with steps (a time given twice), ramps and two influents with
temperatures. RIGHT: my own RK4 of V dC/dt between the breakpoints, using numpy interpolation with the
right side at a step; and in+generation-out-accumulation by the plant's mass balance."""
from tiny import *
from aquakin.plant import *
t=np.array([0,.1,.1,.4,.4,.9,1.0,1.0,2.0]); Q=np.array([100,100,500,500,0,0,300,50,50.]); A=np.array([10,10,80,20,20,5,5,90,90.])
C=np.c_[A,A*0+1]; T=np.linspace(285,295,9)
def build(clock='d',scale=1.0):
    p=Plant('x',time_unit=clock); p.add_unit(CSTRUnit('tank',model,volume=60.,input_port_names=['a','b'],conditions={'T':293.15}))
    p.add_influent('a',InfluentSeries(t=jnp.asarray(t),Q=jnp.asarray(Q),C=jnp.asarray(C),model=model,T=jnp.asarray(T)),to='tank.a')
    p.add_influent('b',model.influent({'A':7.0},Q=40.,T=280.),to='tank.b'); return p
def seg(tt,side):  # value with side at duplicates
    i=np.searchsorted(t,tt,side='right')-1 if side else np.searchsorted(t,tt,side='left')-1
    i=np.clip(i,0,len(t)-2); 
    w=(tt-t[i])/(t[i+1]-t[i]) if t[i+1]>t[i] else 1.
    return [x[i]+w*(x[i+1]-x[i]) for x in (Q,A)]
def ref(tend):
    y=np.array([0.,0.,0.]); bps=[b for b in np.unique(t) if b<tend]+[tend]
    for a,b in zip(bps[:-1],bps[1:]):
        i=[j for j in range(len(t)-1) if t[j]<=a and t[j+1]>=b-1e-12 and t[j+1]>t[j]][0]
        g=lambda s:[x[i]+(s-t[i])/(t[i+1]-t[i])*(x[i+1]-x[i]) for x in (Q,A)]
        n=2000; h=(b-a)/n
        def f(s,y):
            q,ca=g(s); return np.array([(q*(ca-y[0])+40*(7-y[0]))/60-2*y[0],(q*(1-y[1])-40*y[1])/60+2*y[0],(q+40)*(y[0]+y[1])])
        for k in range(n):
            s=a+k*h; k1=f(s,y);k2=f(s+h/2,y+h/2*k1);k3=f(s+h/2,y+h/2*k2);k4=f(s+h,y+h*k3); y=y+h/6*(k1+2*k2+2*k3+k4)
    return y
sv=np.array([0,.05,.1,.25,.4,.65,.95,1.0,1.5,2.0])
for clock,fac in (('d',1.),('h',24.)):
    p=build(clock); s=p.solve((0,2*fac),t_eval=jnp.asarray(sv*fac),rtol=1e-9,balance=True)
    got=np.asarray(s.unit_state('tank')); r=np.array([ref(x)[:2] for x in sv[1:]])
    print(clock,'GOT',got[-1],'RIGHT',r[-1],'max err',np.abs(got[1:]-r).max())
    mb=p.mass_balance(s); print(mb)
    s2=p.solve((0,2*fac),t_eval=jnp.asarray(sv*fac),rtol=1e-9,time_unit=None); 
    sh=p.solve((0,48),t_eval=jnp.asarray(sv*24),rtol=1e-9,time_unit='h'); print('time_unit=h same',np.abs(np.asarray(sh.state)-np.asarray(s.state)).max())
