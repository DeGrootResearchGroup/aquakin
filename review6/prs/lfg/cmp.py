import json,glob,numpy as np,sys
for f in sorted(glob.glob('R_*_lfg')):
    c=f[2:-4]
    def L(v):
        try: return [json.loads(l) for l in open(f'R_{c}_{v}') if l.startswith('{')][-1]
        except Exception: return None
    a,b=L('main8'),L('lfg')
    if not(a and b): print(c,'main8' if a else '-','lfg' if b else '-',open(f'R_{c}_lfg').read()[-200:].replace('\n',' ')); continue
    A,B=np.load(f'o_{c}_main8.npz'),np.load(f'o_{c}_lfg.npz'); o=[]
    for k in sorted(set(A.files)|set(B.files)):
        if k in A.files and k in B.files:
            x,y=A[k],B[k]; s=np.maximum(np.abs(x).max(axis=0) if x.ndim>1 and k=='solve' else np.abs(x),1e-6*np.abs(x).max()+1e-300); o.append(f"{k} {np.nanmax(np.abs(x-y)/s):.0e}{'' if (np.isfinite(x)==np.isfinite(y)).all() else ' NONFINITE DIFF'}{'' if np.isfinite(x).all() else ' nonfin'}")
        else: o.append(k+' ONLY '+('main8' if k in A.files else 'lfg'))
    d=[f"{k} {a.get(k)}/{b.get(k)}" for k in a if (k.startswith('t_') or k in('n','colF','nnzF','colA','colS','rss','steps_all','ssok')) and (k not in('n','ssok') )]
    e=[f'{v}:{k}={j[k]}' for v,j in(('M',a),('L',b)) for k in j if str(j[k]).startswith('ERR')]
    print(f"{c:22} n {a['n']} | {', '.join(o)} | {' '.join(d)} | {a.get('ssok')}/{b.get('ssok')} {e}")
