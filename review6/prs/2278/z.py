# two exchanging tanks / a tank with a settler: organism present in only one of them at the start
import jax,jax.numpy as jnp,numpy as np
from aquakin.integrate.steady import ptc_forward
S0,KS,MU,Y=50.,1.,6.,.6
def rhs(y,D):
    S,X,Z=y; mu=MU*S/(KS+S)   # Z: settler, thickens X by 3 and returns
    R=.5*D
    return jnp.array([D*(S0-S)-mu*X/Y,(mu)*X-(D+R)*X+R*Z,((D+R)*X-(R+.35*D)*Z)*4])
for z0 in (40.,1e-3,1e-12,1e-20,1e-30,0.):
  for hi in (12.,20.,60.):
    y=jnp.array([5.,40.,z0]); out=[]
    for D in [hi]*1+[hi*1.1,hi*1.2,hi,hi*1.1]+[3.]:
        y,r,k,c=ptc_forward(rhs,D,y); out.append((int(k),bool(c),"%.0e"%y[1],"%.0e"%y[2]))
    print("z0",z0,"D",hi,out[0],out[-2],"back",out[-1],flush=True)
