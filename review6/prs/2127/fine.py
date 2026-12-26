"""Switch time in an influent (t_on) and with a fine grid: interval ends against SciPy on the closed form, at the threshold reported."""
src=open('../2056/switch.py').read().split("for n in (1,2):")[0]; exec(src)
from aquakin.plant.influent import InfluentExpression
def ends(P,g,delta):
    v=np.array([P(x) for x in g]); i=v.argmin(); lo=min(v[i],minimize_scalar(P,bounds=(g[max(i-1,0)],g[min(i+1,len(g)-1)]),method='bounded',options=dict(xatol=1e-9)).fun); h=lambda x:P(x)-lo-delta
    a=[x for x in g[:i+1] if h(x)>0]; b=[x for x in g[i:] if h(x)>0]; return (None if not a else brentq(h,a[-1],g[i]),None if not b else brentq(h,g[i],b[0]))
gr=np.linspace(6.9,7.15,51); mk=lambda cf,D,n,sig,pr:(lambda g:minimize_scalar(lambda k:((len(to)/2*np.log(((cf(k,g)-D)[:,:n]**2).sum(0))).sum() if sig=='estimate' else .5*((cf(k,g)-D)[:,:n]**2).sum()/sig**2)+(0 if pr is None else .5*((g-pr[0])/pr[1])**2),bounds=(.05,.2),method='bounded',options=dict(xatol=1e-9)).fun)
def go(tag,plant,name,cf,D,n,sig,pr):
    try:
        r=plant_profile_likelihood(plant,D[:,:n],to,[K],grid=gr,profile_param=name,observables=[('t',['A','B'][:n])],sigma=sig,priors=None if pr is None else aquakin.PriorConfig(extra={name:pr})); print(tag,n,'ch sigma',sig,'prior',pr,'GOT',[None if x is None else round(float(x),5) for x in r.ci],'RIGHT',[None if x is None else round(float(x),5) for x in ends(mk(cf,D,n,sig,pr),gr,r.delta)],'threshold',round(float(r.delta),4))
    except Exception as e: print(tag,n,sig,pr,'RAISED',type(e).__name__,str(e)[:120])
for n in (1,2):
    for sig in ('estimate',.02):
        for pr in (None,(7.1,.03)): go('law',p,'c.t_on',cf,D,n,sig,pr)
q=Plant('q',time_unit='s'); q.add_unit(CSTRUnit(name='t',model=m,volume=100.,input_port_names=['in'],conditions={'T':293.15})); q.add_influent('f',InfluentExpression(m,Q=10.,composition={'A':'1+5*step(t-t_on)'},constants={'t_on':7.}),to='t.in')
def cf2(k,t0):
    M=lambda a:np.array([[-.1-k,0,.1*a],[k,-.1,0],[0,0,0.]]); return np.array([((expm(M(6.)*(t-t0))@expm(M(1.)*t0) if t>t0 else expm(M(1.)*t))@y0)[:2] for t in to])
D2=cf2(.1,7.)+.02*np.random.default_rng(1).normal(size=(15,2))
for n in (1,2):
    for pr in (None,(7.02,.01)): go('influent',q,'f.t_on',cf2,D2,n,'estimate',pr)
