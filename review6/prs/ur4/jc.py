import json,sys,numpy as np
f=lambda v:np.array([float.fromhex(x) for x in v])
for a in sys.argv[1:]:
    x,y=json.load(open(f'n_{a}_base.json')),json.load(open(f'n_{a}_ur4.json')); print('==',a,len(x),len(y),'only base',sorted(set(x)-set(y))[:12],'only branch',sorted(set(y)-set(x))[:14]); same=0
    for k in sorted(set(x)&set(y)):
        if x[k]==y[k]: same+=1; continue
        if isinstance(x[k],list) and isinstance(y[k],list) and len(x[k])==len(y[k]): p,q=f(x[k]),f(y[k]); print('  ',k,f'rel {np.nanmax(abs(p-q)/np.maximum(abs(p),1e-300)):.1e}',p[-1],q[-1])
        else: print('  ',k,'|',str(x[k])[:230],'|',str(y[k])[:230])
    print('   identical',same)
