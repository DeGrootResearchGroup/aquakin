import numpy as np
from scipy.optimize import least_squares
a,b=[np.loadtxt(f,delimiter=",",skiprows=1) for f in ("jar_pH6.7.csv","jar_pH7.1.csv")]
pk=4470.99/293.15-6.0875+.01706*293.15
g=lambda pH:9/31998*10**(2*(pH-pk))*60*1e14
f=lambda x:np.r_[a[:,1]-x[1]*np.exp(-x[0]*g(6.7)*a[:,0]),b[:,1]-x[2]*np.exp(-x[0]*g(7.1)*b[:,0])]
r=least_squares(f,[1,4,4]);s2=(r.fun**2).sum()/14
print(r.x,np.sqrt(np.diag(np.linalg.inv(r.jac.T@r.jac)*s2)), "k if Kw=1e-14:",r.x[0]*10**(2*(14-pk)))
f=lambda x:np.r_[a[:,1]-x[1]*np.exp(-x[0]*g(6.7)*(10**(-.4*(x[3]-2)))**1*a[:,0]),b[:,1]-x[2]*np.exp(-x[0]*g(7.1)*b[:,0])]
r=least_squares(f,[1,4,4,2]);s2=(r.fun**2).sum()/13;print("free OH order",r.x[3],np.sqrt(np.diag(np.linalg.inv(r.jac.T@r.jac)*s2))[3])
