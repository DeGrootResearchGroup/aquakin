"""Grids that draw no warning although a bound is far off: a rate the data bound on one side only (fast first step, k1 = 3, first sample at t = 2), grid of 2 points a decade. RIGHT: the same profile on 41 points round the bound, and my own scipy least squares."""
from cases import *
from scipy.optimize import minimize_scalar,brentq
t=T[:8]; y=(B(t,3.,.05)+.3*W)[:,None]; g1=np.geomspace(.01,1000,11); sg=.01; o=np.argsort(t); kw=dict(observed_species=['B'],sigma=sg)
def L(k1): return minimize_scalar(lambda k2:.5*np.sum((B(t,k1,k2)-y[:,0])**2)/sg**2,bounds=(.02,.12),method='bounded',options=dict(xatol=1e-13)).fun
m0=min(L(k) for k in np.geomspace(.2,500,400)); own=brentq(lambda k:L(k)-m0-1.92,.2,3.); print(TREE,'own lower bound',own,'rise on the grid',[round(L(k)-m0,2) for k in g1])
for lab,g in(('2 points a decade',g1),('3 a decade',np.geomspace(.01,1000,16)),('fine',np.geomspace(.5,20,41))): run(lab,rc,y,t,['k1','k2'],None,g=g,transforms=dict(k1='positive_log',k2='positive_log'),**kw)
