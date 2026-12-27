"""Interleaved timing: one worker per tree, called in turn, so that other load hits both. Prints medians and minima of CPU and wall seconds and of the per-pair ratio."""
import sys,subprocess,os,json,numpy as np
S="/tmp/claude-0/s/258095737608/scratchpad"
if sys.argv[1]=="worker":
    import time,resource,warnings; warnings.simplefilter("ignore"); src=open("tim.py").read(); real=sys.stdout; sys.stdout=sys.stderr; F={}
    src=src[:src.index("def tm(")]+"def tm(l,f,k=5): F[l]=__import__('types').FunctionType(f.__code__,dict(G()))\n"+src[src.index("s=aquakin.load_model_from_file"):]; sys.argv=["tim.py",sys.argv[2]]; ns=dict(F=F,G=lambda:ns,__name__="w"); exec(src,ns)
    for l,f in F.items(): t=time.time(); np.asarray(f()); F[l]=(f,time.time()-t)
    print(json.dumps(dict(names=list(F),first=[F[l][1] for l in F])),file=real,flush=True)
    for line in sys.stdin:
        l=line.rstrip("\n"); w,c=time.perf_counter(),time.process_time(); x=np.asarray(F[l][0]()); print(json.dumps([time.perf_counter()-w,time.process_time()-c,float(np.abs(x).sum()),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6]),file=real,flush=True)
else:
    k=int(sys.argv[2]); W={}
    for t in ("ezbase","ez"):
        W[t]=subprocess.Popen([sys.executable,"pair.py","worker",sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open("pair.err","w"),text=True,env={**os.environ,"PYTHONPATH":f"{S}/pr/{t}"}); W[t].head=json.loads(W[t].stdout.readline())
    for n,l in enumerate(W["ez"].head["names"]):
        R={t:[] for t in W}
        for i in range(k):
            for t in (("ezbase","ez") if i%2 else ("ez","ezbase")): W[t].stdin.write(l+"\n"); W[t].stdin.flush(); R[t].append(json.loads(W[t].stdout.readline()))
        a,b=np.array(R["ezbase"]),np.array(R["ez"]); print(f"{l:30s} CPU min {a[:,1].min():.4f} -> {b[:,1].min():.4f} ({b[:,1].min()/a[:,1].min():.2f}x) median ratio cpu {np.median(b[:,1]/a[:,1]):.2f} wall {np.median(b[:,0]/a[:,0]):.2f} | first {W['ezbase'].head['first'][n]:.1f} -> {W['ez'].head['first'][n]:.1f} s | sum rel diff {abs(b[0,2]-a[0,2])/abs(a[0,2]):.1e} | peak {a[:,3].max():.2f} -> {b[:,3].max():.2f} GB",flush=True)
    for w in W.values(): w.stdin.close(); w.wait()
