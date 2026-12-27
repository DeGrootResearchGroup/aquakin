"""One tank, sinusoidal feed Q=100(1+amp sin 2 pi t), tracer feed 5+2cos(2 pi t), constant outflow: it fills to full, stays, drains, every day.
RIGHT: my own scipy solve of volume and tracer with the documented rule (feed to the bypass over the last 1 % below full; released share the same), split at the switch; derivatives by central differences of it."""
from st2 import *
from scipy.integrate import solve_ivp
def own(V=40.,out=100.,amp=.9,q0=100.,f0=.6,T=3.3,Vd=50.,C0=None,x0V=None,k=0.):
    band=.01*V; full=.9*V; cut=max(.1*V-band,band)
    def flows(t,v):
        Q=q0*(1+amp*np.sin(2*np.pi*t)); pump=np.clip((v-cut)/band,-1,1); rel=max(pump*out+(1-pump)*min(out,Q),0.); s=Q-out
        room=min((full-v)/band,1.) if s>0 else 1.; st=max(room,0.); sp=max(-room,0.)*s
        rise=room*(Q-rel) if room>0 else room*s; return Q,st*rel,(1-st)*Q+sp,st*Q,sp,rise
    def f(t,y):
        v,c,d=y[:3]; Q,o,b,sto,sp,rise=flows(t,v); ci=5+2*np.cos(2*np.pi*t); cb=(ci*(b-sp)+c*sp)/b if b>0 else ci; return [rise,sto/v*(ci-c),(o*(c-d)+b*(cb-d))/Vd-k*d,o,o*c]
    # split where Q crosses out
    ts=[0.,T]; s=(out/q0-1)/amp if amp else 2
    if abs(s)<1: a=np.arcsin(s)/(2*np.pi); ts+=[n+x for n in range(-1,int(T)+2) for x in(a,.5-a) if 0<n+x<T]
    ts=sorted(ts); y=[(f0*40. if x0V is None else x0V),C0[0],C0[1],0.,0.]
    for a,b in zip(ts,ts[1:]):
        r=solve_ivp(f,(a+1e-13,b-1e-13),y,method='LSODA',rtol=1e-11,atol=1e-12,max_step=.005); y=r.y[:,-1]
    return y
if __name__=='__main__':
    p=base(V=40.,amp=.9,f0=.6); q=p.default_parameters(); y=p.initial_state(); nm=p.parameter_names(); print(nm); iA=m.species_index['A']; ls=p._state_layout; a,b=ls['st'][0],ls['down'][0]; C0=(float(y[a+iA]),float(y[b+iA])); K=[float(q[i]) for i,n in enumerate(nm) if n.endswith('.k')]
    print('k',K,'V state index',[a+m.n_species]); ix=jnp.array([a+m.n_species,a+iA,b+iA]); T=float(sys.argv[1]) if len(sys.argv)>1 else 3.3
    F=lambda z,r=1e-7,**k:p.solve((0.,T),jnp.array([T]),params=z,rtol=r,atol=1e-1*r,**k).state[-1,ix]
    print(TREE,'value T',T,'plant',np.asarray(F(q)),'tight',np.asarray(F(q,1e-10)),'own',np.round(own(C0=C0,k=K[0] if K else 0.,T=T)[:3],7))
    for n,key,x in(('st.volume','V',40.),('st.output_flow','out',100.),('f.amp','amp',.9),('f.q0','q0',100.)):
        i=p.parameter_index(n); h=1e-4*x; o=lambda v:np.array(own(**{key:v},C0=C0,k=K[0] if K else 0.,T=T)[:3]); R=(o(x+h)-o(x-h))/2/h; R2=(o(x+h/3)-o(x-h/3))/2/h*3
        P=(np.asarray(F(q.at[i].add(h),1e-10))-np.asarray(F(q.at[i].add(-h),1e-10)))/2/h
        print(f'{TREE} d/d {n:14} RIGHT own {np.round(R,5)} (step/3 {np.round(R2,5)}) plant differences {np.round(P,5)}')
        for rl,d,Jc in ROUTES:
            try: g=np.asarray(Jc(lambda v:F(q.at[i].set(v),diff=d))(q[i])); print(f'      {rl:10} GOT {np.round(g,5)}',flush=True)
            except Exception as e: print('     ',rl,type(e).__name__,str(e)[:150])
