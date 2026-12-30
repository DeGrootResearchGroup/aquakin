import numpy as np
a,b=np.load('s_cl.npz'),np.load('s_knbase.npz')
for k in a: 
    x,y=a[k],b[k]
    if x.shape!=y.shape: print(k,'SHAPE',x.shape,y.shape); continue
    e=np.abs(x-y)/(np.abs(y)+1e-6*np.abs(y).max()+1e-30); print(k,f'{e.max():.1e}',end='; ')
