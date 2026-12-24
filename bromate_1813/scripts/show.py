import json,numpy as np,os
V=[t for t in ['a','b01','c01','b98','c98','b94'] if os.path.exists(f'../results/out_{t}.json')]; D={t:json.load(open(f'../results/out_{t}.json')) for t in V}
f=lambda x:f'{min(x):.2f}-{max(x):.2f} med {np.median(x):.2f}'
for k in ['tableI','circles_sink','circles_CT','squares_CT','squares_sink','haag_BrO3','haag_HOBr']: 
    print(k); [print('   ',t,f(D[t][k])) for t in V]
for k in sorted({k for t in V for k in D[t] if k.startswith('pilot')}):
    print(k); [print('   ',t,np.round(D[t][k],2)) for t in V if k in D[t]]
