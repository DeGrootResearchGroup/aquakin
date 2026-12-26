import json, numpy as np
L=lambda t:{(a,b):r for a,b,r in map(json.loads,open(f'ver_{t}.jsonl'))}
h,o=L('head'),L('v060')
for k,r in h.items():
    q=o.get(k)
    if q is None: print(k,'no 0.6.0 run', r.get('err','ok')); continue
    if 'err' in r or 'err' in q: print(k,'HEAD',r.get('err','ok')[:150],'| 0.6.0',q.get('err','ok')[:150]); continue
    A,B=np.array(r['C']),np.array(q['C']); d=np.abs(A-B)/(np.abs(B)+1e-2); top=np.argsort(-d)[:4]
    print(k,'same' if d.max()<5e-3 else [(r['sp'][i],round(A[i],4),round(B[i],4)) for i in top if d[i]>5e-3],'warn' if r['w'] else '', r['w'][:1] if r['w'] else '')
