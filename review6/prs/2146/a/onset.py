"""A full tank whose feed falls slowly below the outflow: at that moment the tank stops bypassing and starts to release and take in feed (a jump in both outlets). The moment moves with the outflow and the feed.
Tank 40 m3 starts at 35.2 (full 36), reaches full before t = 0.5; feed 100(1+amp sin 2 pi t), tracer 5+2cos(2 pi t); outflow 100. RIGHT: my own scipy solve split at the switch, by central differences."""
from day import *
import day
amp=float(sys.argv[1]); T=float(sys.argv[2]); f0=.88
p=base(V=40.,amp=amp,f0=f0); q=p.default_parameters(); y=p.initial_state(); nm=p.parameter_names(); iA=m.species_index['A']; ls=p._state_layout; a,b=ls['st'][0],ls['down'][0]; C0=(float(y[a+iA]),float(y[b+iA])); k=.1; ix=jnp.array([a+m.n_species,a+iA,b+iA])
F=lambda z,r=1e-7,**kw:p.solve((0.,T),jnp.array([T]),params=z,rtol=r,atol=1e-1*r,**kw).state[-1,ix]
O=lambda **kw:np.array(own(**{**dict(V=40.,out=100.,amp=amp,q0=100.,f0=f0),**kw},x0V=.88*40.,C0=C0,k=k,T=T)[:3])
print(TREE,'amp',amp,'T',T,'value plant',np.asarray(F(q)),'own',O())
for n,key,x in(('st.output_flow','out',100.),('f.q0','q0',100.),('st.volume','V',40.)):
    i=p.parameter_index(n); R=[(O(**{key:x+h})-O(**{key:x-h}))/2/h for h in(1e-2,3e-3)]
    h=1e-2; P=(np.asarray(F(q.at[i].add(h),1e-10))-np.asarray(F(q.at[i].add(-h),1e-10)))/2/h
    print(f'{TREE} d/d {n:14} RIGHT own {np.round(R[0],5)} smaller step {np.round(R[1],5)} plant differences {np.round(P,5)}')
    for rl,d,Jc in ROUTES: 
        g=np.asarray(Jc(lambda v:F(q.at[i].set(v),diff=d))(q[i])); print(f'      {rl:10} GOT {np.round(g,5)}',flush=True)
