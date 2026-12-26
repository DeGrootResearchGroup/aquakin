import subprocess,sys,os,statistics as st
S=sys.argv[1]; sides=sys.argv[2].split(','); cases=sys.argv[3].split(','); N=int(sys.argv[4])
W={}
for s in sides:
    e=dict(os.environ,PYTHONPATH=f'{S}/pr/{s}'); e.pop('JAX_COMPILATION_CACHE_DIR',None)
    W[s]=subprocess.Popen([sys.executable,'worker.py'],stdin=-1,stdout=-1,stderr=open(f'err_{s}.txt','w'),env=e,text=True)
for s in sides: assert W[s].stdout.readline().strip()=='ready',s
def go(s,c):
    W[s].stdin.write(c+'\n'); W[s].stdin.flush(); t,r=W[s].stdout.readline().split(' ',1); return float(t),r.strip()
for c in cases:
    f={s:go(s,c) for s in sides}; T={s:[] for s in sides}
    for i in range(N):
        for s in sides[i%len(sides):]+sides[:i%len(sides)]: T[s].append(go(s,c)[0])
    for s in sides: print(f"{c:13}{s:6} first {f[s][0]:6.1f} again min {min(T[s]):6.2f} median {st.median(T[s]):6.2f}  sum {f[s][1]}",flush=True)
for s in sides: W[s].stdin.close()
