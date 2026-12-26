src=open('plant.py').read().split("for n in (1,2):")[0]; exec(src)
from scipy.optimize import minimize
L=lambda k,g:(7.5*np.log(((cf(k,g)-D)**2).sum(0))).sum()
g=np.linspace(.1,.34,17); xs=np.linspace(-6,1,141); 
dl=np.array([min(min(L(np.exp(x),q) for x in xs),min(minimize_scalar(lambda x:L(np.exp(x),q),bounds=(a,a+.2),method='bounded',options=dict(xatol=1e-9)).fun for a in np.arange(-4,0,.2))) for q in g]); print('RIGHT, all minima searched',np.round(dl-dl.min(),3))
r=plant_profile_likelihood(p,D,to,['m.k'],grid=g,profile_param='c.g',observables=[('t',['A','B'])],sigma='estimate',delta=1.92); print('GOT  ',np.round(r.delta_loss,3))
fine=np.linspace(.18,.215,29); r=plant_profile_likelihood(p,D,to,['m.k'],grid=fine,profile_param='c.g',observables=[('t',['A','B'])],sigma='estimate',priors=aquakin.PriorConfig(extra={'c.g':(.25,.01)},use_model=False)); print('fine grid ci',r.ci,'RIGHT [0.196563, 0.202554]')
