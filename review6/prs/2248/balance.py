import re,sys,datetime as d
from pathlib import Path
L=Path(sys.argv[1]); order=[l.strip() for l in open(sys.argv[2]) if "::" in l]; pos={n:i for i,n in enumerate(order)}
# prefix without parameters' trailing oddities: match on the log's text
rx=re.compile(r"^(\S+Z) \[(gw\d)\] \[\s*\d+%\] (PASSED|SKIPPED|XFAIL|FAILED|XPASS)\S* (tests/integration/.*?)\s*$")
def ts(s): return d.datetime.fromisoformat(s[:26]).timestamp()
for run in ("52448545576","52456149180"):
  T={}; print("run",run)
  for k in range(1,7):
    last={}; start=None; n=0; first=end=None
    for l in open(L/f"{run}_{k}.txt",encoding="utf8",errors="replace"):
      if start is None and re.search(r"scheduling tests via|workers? \[\d+ item|created: 2/2",l): start=ts(l.split()[0].lstrip("\ufeff"))
      m=rx.match(l)
      if m:
        t=ts(m[1]); s=last.get(m[2],start or t); T[m[4]]=t-s; last[m[2]]=t; n+=1; first=first or t; end=t
    print("  shard",k,"tests",n,"min of tests",round((end-(start or first))/60,1),"half the worker time",round(sum(v for a,v in T.items() if 1 and a in T)/120 ,1) if k==6 else "")
  miss=[n for n in order if n not in T]; print("  times for",len(order)-len(miss),"of",len(order),"tests; unknown",len(miss))
  for N in (6,7,8,9,10,12):
    q,r=divmod(len(order),N); i=0; out=[]
    for g in range(N):
      c=q+(g<r); w=[0,0]
      for t in order[i:i+c]: j=w.index(min(w)); w[j]+=T.get(t,0)
      out.append(round(max(w)/60,1)); i+=c
    print("  ",N,"longest",max(out),out)
  A=globals().setdefault("ALL",{}); A[run]=T
a,b=ALL["52448545576"],ALL["52456149180"]; g=lambda N,k:[order[i] for i in range(len(order)) if (lambda q,r:(i<(q+1)*r and i//(q+1)==k-1) or (i>=(q+1)*r and r+(i-(q+1)*r)//q==k-1))(*divmod(len(order),N))]
s2=g(6,2); g3=g(9,3); miss=[t for t in s2 if t not in b]
print("shard 2 of 6:",len(s2),"missing",len(miss),"of which in group 2,3 of 9:",len(set(miss)&set(g(9,2))),len(set(miss)&set(g3)))
seen=[t for t in s2 if t in b and t in a]; r=sum(b[t] for t in seen)/sum(a[t] for t in seen); print("slow runner / CI, same tests: ratio",round(r,2),"worker-min seen",round(sum(b[t] for t in s2 if t in b)/60,1))
m=sum(a.get(t,0) for t in miss)*r/60; print("missing, by CI times x ratio, worker-min",round(m,1),"-> shard 2 of 6 would need",round((sum(b.get(t,0) for t in s2)/60+m)/2,1),"min; group 3 of 9:",round((sum(b.get(t,0) for t in g3)/60+sum(a.get(t,0) for t in miss if t in set(g3))*r/60)/2,1),"group 2 of 9",round((sum(b.get(t,0) for t in g(9,2))/60)/2,1))
for N in (9,10,11,12): 
  e=[]
  for k in range(1,N+1): e.append(round(sum((b[t] if t in b else a.get(t,0)*r) for t in g(N,k))/120,1))
  print(N,"nightly est.",max(e),e)
# other nights' ratio per shard
for k in range(1,7):
  x=[t for t in g(6,k) if t in a and t in b]; print("shard",k,"nightly/CI ratio",round(sum(b[t] for t in x)/sum(a[t] for t in x),2))
