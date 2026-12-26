# numpy only: coverage and mean width of the profile interval of one slope when 0, 1 or 2 extra "fitted" quantities do not affect the data
import numpy as np
from scipy.stats import t as T
rng=np.random.default_rng(0)
for N in (5,8,12,20):
    x=np.linspace(1,2,N); X=x@x; y=rng.standard_normal((200000,N)); ah=y@x/X; s0=((y-ah[:,None]*x)**2).sum(1); lr=N/2*np.log((y**2).sum(1)/s0)
    for extra in (0,1,2):
        nu=N-1-extra; d=N/2*np.log1p(T.ppf(.975,nu)**2/nu); hw=np.sqrt(np.expm1(2*d/N)); d0=N/2*np.log1p(T.ppf(.975,N-1)**2/(N-1))
        print(N,"points, unseen",extra,"delta %.2f coverage %.4f width/right %.2f"%(d,(lr<d).mean(),hw/np.sqrt(np.expm1(2*d0/N))))
