exec(open("2262/n.py").read().split('p=dig(); y=')[0].replace('exec(open("2198/a.py").read()','exec(open("2198/a.py").read().replace("f=1. if tu","f=1. if 1 or tu")'))
D=lambda a,b:float(np.max(np.abs(np.asarray(a)-np.asarray(b))/(np.abs(np.asarray(b))+1e-6))); good=None
for tu in ("d","h","min","s"):
  q=dig(tu=tu); good=q.steady_state(**K).state if good is None else good
  for tol in (1e-6,1e-6/{"d":1,"h":24,"min":1440,"s":86400}[tu]):
    b=0;n=0;m=0;its=[]
    for s in range(12): r=q.steady_state(y0=moved(q,s,.2),tol=tol,**K); its.append(r.iterations); n+=not r.converged; b+=D(r.state,good)>1e-2; m=max(m,D(r.state,good))
    print("digester clock",tu,f"tol {tol:.1e} of 12: not conv",n,"away from the right one",b,"by at most",m,"its",max(its),flush=True)
