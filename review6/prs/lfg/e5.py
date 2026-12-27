"""recycle 0 until t=.3: main8 and the branch against the dense solve"""
from edge import *
src=open('e2.py').read(); sys.argv=['e2','none']; exec(src[src.index('def call'):src.index('for n,f,vs')])
p=call('step')
r={}
for rt in (1e-6,1e-10):
    for k in(True,False):
        if rt<1e-9 and k: continue
        r[rt,k]=np.asarray(p.solve((0.,.5),t_eval=te,rtol=rt,atol=rt*100,integrator=IntegratorConfig(colored_jacobian=k)).state[-1])
ref=r[1e-10,False]; print(TREE,{k:f'{np.max(abs(v-ref)/np.maximum(abs(ref),1e-3)):.2e}' for k,v in r.items()},'coloured - dense',f'{np.max(abs(r[1e-6,True]-r[1e-6,False])/np.maximum(abs(ref),1e-3)):.1e}')
