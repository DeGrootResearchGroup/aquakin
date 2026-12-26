"""Random mixes of state and time events on A->B, against an exact event-by-event simulation."""
from common import *
import sys
m=fx("simple_model"); rng=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2])
RR={}
bad=0; W=[]
low=[lambda t,y,p,a=a:y[0]-a*p[0]/0.1 for a in (0.5,0.8,0.31)]; hi=[lambda t,y,p,a=a:y[1]-a for a in (0.6,1.1)]
TT=[lambda t,y,p,a=a:jnp.sin(t-a) for a in (0.7,)]
for i in range(N):
    order=int(rng.choice([3,5])); rtol=float(rng.choice([1e-6,1e-8]))
    r=RR.setdefault((order,rtol),BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rtol,integrator=IntegratorConfig(order=order))))
    k=float(rng.choice([0.1,0.2,0.05])); y0=np.array([rng.uniform(.2,3),rng.uniform(0,1.5)]); t0=float(rng.choice([0,5.,-7.])); t1=t0+30
    te=np.sort(rng.uniform(t0,t1,6)); te[0]=t0; te[-1]=t1
    spec=[]; evs=[]
    for j in range(rng.integers(1,4)):
        kind=rng.choice(["A","B","T"]); 
        what=rng.choice(["dA","dB","none","halve","swap"])
        v=float(rng.uniform(.1,1.2))
        ap={"dA":lambda t,y,p,v=v:y.at[0].add(v),"dB":lambda t,y,p,v=v:y.at[1].add(v),"none":None,"halve":lambda t,y,p:y*.5,"swap":lambda t,y,p:y[::-1]}[what]
        npap={"dA":lambda y,v=v:y+np.array([v,0]),"dB":lambda y,v=v:y+np.array([0,v]),"none":lambda y:y,"halve":lambda y:y*.5,"swap":lambda y:y[::-1].copy()}[what]
        if kind=="T":
            ts=np.sort(rng.uniform(t0+.1,t1-.1,2)); 
            if rng.random()<.4: ts[0]=te[2]
            ts=np.unique(ts); evs.append(Event(at_times=ts.tolist(),apply=ap,name=f"T{j}")); spec.append(("T",ts,None,npap,f"T{j}",what,v))
        else:
            q=rng.integers(3 if kind=="A" else 2); d=int(rng.choice([-1,1,0]))
            evs.append(Event(cond_fn=(low if kind=="A" else hi)[q],direction=d,apply=ap,name=f"{kind}{j}"))
            spec.append((kind,([.5,.8,.31][q]*k/.1 if kind=="A" else [.6,1.1][q]),d,npap,f"{kind}{j}",what,v))
    # exact
    t=t0;y=y0.copy();log=[];out=np.full((6,2),np.nan);out[0]=y;ok=True;cl=1
    while t<t1 and len(log)<60:
        c=[]
        for s in spec:
            if s[0]=="T": c+= [(x,s) for x in s[1] if x>t+1e-12]
            elif s[0]=="A" and s[2]!=1 and y[0]>s[1]*(1+1e-9): c.append((t+np.log(y[0]/s[1])/k,s))
            elif s[0]=="B" and s[2]!=-1 and y[1]<s[1]*(1-1e-9) and y[0]+y[1]>s[1]:
                c.append((t-np.log((y[0]+y[1]-s[1])/y[0])/k,s))
        c=[x for x in c if x[0]<=t1]; tn=min([x[0] for x in c],default=t1)
        adv=lambda tt:np.array([y[0]*np.exp(-k*(tt-t)),y[1]+y[0]*(1-np.exp(-k*(tt-t)))])
        i_=(te>t)&(te<=tn); 
        for q in np.where(i_)[0]: out[q]=adv(te[q])
        y=adv(tn); f=[x for x in c if abs(x[0]-tn)<1e-7]; near=sorted(x[0]-tn for x in c); 
        if len(near)>1 and near[1]<1e-3: ok=False
        t=tn
        for _,s in f: y=s[3](y); log.append((tn,s[4]))
        # state put within roundoff/near a threshold: ambiguous
        for s in spec:
            if s[0]=="A" and s[5]!="none" and abs(y[0]-s[1])<1e-4: ok=False
    if len(log)>=60 : continue
    # a jump off/onto thresholds counts by next state only
    s=tryit(lambda:r.solve(jnp.asarray(y0),(t0,t1),te,params=jnp.array([k]),events=evs))
    if isinstance(s,str): print("FAIL",i,ok,s[:100],[(a[0],a[1],a[2],a[5]) for a in spec]); continue
    names=[n for _,n in s.events_log]==[n for _,n in log]
    e=np.abs(np.asarray(s.C)-out).max()/rtol
    if (not names or e>300) and ok: 
        print("BAD",i,order,rtol,k,y0,t0,names,f"{e:.3g}",[(a[0],a[1],a[2],a[5],a[6]) for a in spec]); print("   got",[(round(a,5),b) for a,b in s.events_log][:6],"\n   ref",[(round(a,5),b) for a,b in log][:6]); bad+=1
    elif ok: W.append((e,order,len(log)))
for o in (3,5):
    w=[x[0] for x in W if x[1]==o]; print("order",o,"n",len(w),"median",np.median(w),"max",max(w))
print("bad",bad)
