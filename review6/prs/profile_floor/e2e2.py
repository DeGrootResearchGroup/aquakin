"""Real fits with a wall: Monod uptake with K's lower bound close to the estimate; batch reactor (hits 0 and 1 of find.py), then a plant tank. RIGHT: exact solution (reactor), a 41-point profile (plant)."""
import pickle; src=open('e2e.py').read().split('if __name__')[0]; exec(src); from aquakin.plant import *; H=pickle.load(open('hits.pkl','rb')); A_=sys.argv[1]
q_=lambda c:tuple(None if x is None else round(float(x),3) for x in c)
def call(f):
    with warnings.catch_warnings(record=True) as W: warnings.simplefilter('always'); p=f()
    return p,sorted({str(w.message)[:95] for w in W if 'x64' not in str(w.message)})
if A_=='r':
    for A0,K0,T,s,est,sd,kb,ab,g,_ in H[:2]:
        f=lambda mu,K:K*np.real(lambertw(A0/K*np.exp((A0-mu*T)/K))); y=f(1.,K0)+s*np.random.default_rng(sd).normal(size=len(T)); a=time.time()
        p,W=call(lambda:aquakin.profile_likelihood(r,m.default_concentrations(),y[:,None],T,['r.mu','r.K'],grid=g,profile_param='r.mu',observed_species=['A'],loss='nll',sigma='estimate' if est else s,priors=None,initial_params=m.default_parameters().at[list(m.parameters).index('r.K')].set(K0) if 1 else None,optimizer=OptimizerConfig(n_starts=1,bounds={'r.K':tuple(map(float,kb))})))
        fine=np.linspace(max(.2,g[0]-.3),g[-1]+.5,1201); L=exact(y,s,kb,fine,len(T),est,f=f); L-=L.min(); ok=np.flatnonzero(L<p.delta); R=(fine[ok[0]] if ok[0] else None,fine[ok[-1]] if ok[-1]<len(L)-1 else None)
        print(TREE,'reactor K0',round(K0,2),'bounds',np.round(kb,2),'sigma',('estimate' if est else s),'delta',round(p.delta,4),'grid',np.round(g,2).tolist(),'\n   dl',np.round(p.delta_loss,2).tolist(),'at_bound',[len(q.at_bound) for q in p.fits],'\n   RIGHT',q_(R),'GOT',q_(p.ci),W,f'{time.time()-a:.0f}s',flush=True)
else:
    m=aquakin.load_model_from_file('monod9.yaml')
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('t',m,volume=10.,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('f',m.influent({'A':5.,'B':0.},Q=2.),to='t.in'); q=p.default_parameters(); names=p.parameter_names(); mu,K=[next(n for n in names if n.endswith(e)) for e in('.mu','.K')]; K0=9.; q=q.at[p.parameter_index(K)].set(K0)
    T=np.array([.5,1.,2.,3.,4.5,6.,8.]); y=np.asarray(p.stream(p.solve((0.,8.),jnp.asarray(T),params=q,rtol=1e-8),'t.out').C_named('A'))+.05*np.random.default_rng(4).normal(size=7)
    F=lambda g,est:call(lambda:plant_profile_likelihood(p,y[:,None],jnp.asarray(T),[mu,K],target='t',observed_channels=['A'],grid=g,profile_param=mu,loss='nll',sigma='estimate' if est else .05,priors=None,optimizer=OptimizerConfig(n_starts=1,bounds={K:(6.5,30.)})))
    import core
    for est in(True,False):
        a=time.time(); fg=np.linspace(.3,3.1,41); P,_=F(fg,est); fine=np.linspace(fg[0],fg[-1],5601); z=np.interp(fine,fg,P.delta_loss); ok=np.flatnonzero(z<P.delta); R=(fine[ok[0]],fine[ok[-1]]); print(TREE,'plant est',est,'delta',round(P.delta,4),'fine ci',q_(P.ci),'linear on it',q_(R),f'{time.time()-a:.0f}s',flush=True)
        W_=R[1]-R[0]
        for n,l,h in((8,.12,.2),(9,.3,.15),(11,.25,.3)):
            g=np.linspace(max(R[0]-l*W_,.25),R[1]+h*W_,n); pp,W=F(g,est); print('   coarse',np.round(g,2).tolist(),'dl',np.round(pp.delta_loss,2).tolist(),'at_bound',[len(q.at_bound) for q in pp.fits],'GOT',q_(pp.ci),{k:q_(v[0](g,pp.delta_loss,pp.delta)) for k,v in core.T.items()},W,flush=True)
