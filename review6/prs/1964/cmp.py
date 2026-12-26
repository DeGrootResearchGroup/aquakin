import pickle,sys,numpy as np
A,B=pickle.load(open(sys.argv[1],"rb")),pickle.load(open(sys.argv[2],"rb"))
def d(a,b,p):
    if type(a)!=type(b): yield p,a,b; return
    if isinstance(a,dict):
        for k in set(a)|set(b): yield from d(a.get(k),b.get(k),f"{p}/{k}")
    elif isinstance(a,list):
        if len(a)!=len(b): yield p,len(a),len(b)
        for i,(x,y) in enumerate(zip(a,b)): yield from d(x,y,f"{p}/{i}")
    elif isinstance(a,np.ndarray):
        if a.shape!=b.shape: yield p,a.shape,b.shape
        elif a.dtype!=object and not np.array_equal(a,b,equal_nan=a.dtype.kind=="f"): yield p,"maxdiff",float(np.max(np.abs(a-b)))/max(1e-300,float(np.max(np.abs(a))))
    elif a!=b and not(a!=a and b!=b): yield p,a,b
for (k,m) in B:
    if (k,"live") in A:
        n=list(d(A[k,"live"],B[k,m],k)); print(k,m,"identical" if not n else n[:4])
