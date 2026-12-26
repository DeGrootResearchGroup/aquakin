from common import *
m=load(CHAIN); p0=np.array([0.3,0.12,0.2]); 
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
R={T:tight(m,T) for T in (293.15,300.0,285.0)}
order=[m.param_index[n] for n in NAMES]
tr0={"r1.k1":"positive_log","r2.k2":"none","r3.s":"logit"}
to={"positive_log":np.log,"none":lambda x:x,"logit":lambda x:np.log(x/(1-x))}
fr={"positive_log":np.exp,"none":lambda x:x,"logit":lambda x:1/(1+np.exp(-x))}
def lin(C,p): return jnp.array([C[0]+0.5*C[1], p[order[0]]*C[2]])
def lint(t,C,p): return jnp.array([C[0]*jnp.exp(-0.1*t)+C[1]])
worst=0
for it in range(24):
    ne=rng.integers(1,4); free=list(rng.permutation(NAMES)[:rng.integers(1,4)])
    trs={n:rng.choice(["positive_log","none","logit"]) for n in free if rng.random()<.5}
    tr=[trs.get(n,tr0[n]) for n in free]
    p=p0*rng.uniform(.7,1.4,3); pj=np.zeros(3); pj[order]=p
    icm=rng.choice(["no","pools","total"]); ics={"no":[],"pools":["B","A"],"total":["A","B","C"]}[icm]; pls=rng.choice([0,1])
    fic=None if icm=="no" else aquakin.FreeICConfig(ics,fixed_total=icm=="total",prior_log_std=0.7 if pls else None)
    pri=rng.choice([0,1,2]); prior=[None,aquakin.PriorConfig(),aquakin.PriorConfig(extra={"r2.k2":(0.1,0.02),"r1.k1":(0.2,.1)},use_model=False)][pri]
    exps=[];spec=[]
    for e in range(ne):
        T=rng.choice(list(R)); C0=rng.uniform(.2,3,3); nt=rng.integers(2,7); unit=rng.choice([None,"min"])
        t=np.sort(rng.uniform(.1,20,nt)); tu=t/60 if unit else t
        kind=rng.choice(["sp","all","lin","lint"])
        sp={"sp":list(rng.permutation(["A","B","C"])[:2]),"all":["A","B","C"]}.get(kind)
        no={"sp":2,"all":3,"lin":2,"lint":1}[kind]
        sf=rng.choice(["s","c","tc"]); sig={"s":0.03,"c":rng.uniform(.01,.1,no),"tc":rng.uniform(.01,.1,(nt,no))}[sf]
        full=np.broadcast_to(sig,(nt,no)).copy(); su=None
        if sp and rng.random()<.5: su={sp[0]:"ug/L"}; full[:,0]/=1000
        mask=None
        if rng.random()<.5:
            mask=rng.random((nt,no))<.7; mask[0,0]=True
        exps.append(aquakin.Experiment(jnp.asarray(C0),jnp.asarray(tu),sig,observed_species=None if kind=="all" else sp,reactor=None if T==293.15 else R[T],
            observation_fn={"lin":lin,"lint":lint}.get(kind),time_unit=unit,mask=mask,sigma_units=su))
        spec.append((T,C0,t,tu,kind,sp,full,mask))
    fim=aquakin.fisher_information(R[293.15],exps,free,params=jnp.asarray(pj),transforms=trs or None,free_ic=fic,priors=prior)
    # reference
    m_ic=len(ics)-(icm=="total") if ics else 0
    th0=[to[x](p[NAMES.index(n)]) for n,x in zip(free,tr)]
    for s in spec:
        c=[s[1]["ABC".index(q)] for q in ics]
        th0+= list(np.log(np.array(c[1:])/c[0])) if icm=="total" else list(np.log(c)) if c else []
    th0=np.array(th0,dtype=complex)
    def out(th):
        q=p.astype(complex)
        for i,(n,x) in enumerate(zip(free,tr)): q[NAMES.index(n)]=fr[x](th[i])
        r=[]
        for e,(T,C0,t,tu,kind,sp,full,mask) in enumerate(spec):
            c=C0.astype(complex); z=th[len(free)+e*m_ic:len(free)+(e+1)*m_ic]
            if icm=="pools":
                for k,sn in enumerate(ics): c["ABC".index(sn)]=np.exp(z[k])
            if icm=="total":
                w=np.concatenate([[1],np.exp(z)]); w=w/w.sum()*C0.sum()
                for k,sn in enumerate(ics): c["ABC".index(sn)]=w[k]
            Y=chain_ref(*q,c,T,t)
            y={"sp":lambda:Y[:,["ABC".index(a) for a in sp]],"all":lambda:Y,"lin":lambda:np.stack([Y[:,0]+.5*Y[:,1],q[0]*Y[:,2]],1),"lint":lambda:(Y[:,0]*np.exp(-.1*tu)+Y[:,1])[:,None]}[kind]()
            y=y/full
            if mask is not None: y=np.where(mask,y,0)
            r.append(y.ravel())
        return np.concatenate(r)
    h=1e-20; J=np.stack([out(th0+1j*h*np.eye(len(th0))[k]).imag/h for k in range(len(th0))],1)
    F=J.T@J
    pp={0:{},1:{"r1.k1":.05},2:{"r2.k2":.02,"r1.k1":.1}}[pri]
    for i,(n,x) in enumerate(zip(free,tr)):
        if n in pp:
            d=fr[x](th0[i]+1j*h).imag/h; F[i,i]+=(d/pp[n])**2
    if pri and pls and icm!="no":
        for k in range(len(free),len(th0)): F[k,k]+=1/.7**2
    d=np.sqrt(np.diag(F)); d[d==0]=1
    err=np.abs((fim.matrix-F)/np.outer(d,d)).max(); worst=max(worst,err)
    print(it,ne,free,tr,icm,pri,[s[4] for s in spec],"err %.1e"%err,"BAD" if err>1e-5 else "")
    try:
        ref=np.sqrt(np.diag(np.linalg.inv(F))); got=fim.std(); rs=np.array(list(got.values()))/np.abs(fim._dphys())
        ident=aquakin.identifiability(fim,bound="full"); 
        e2=np.abs(rs/ref-1).max(); e3=np.abs(np.array(list(ident.std.values()))/np.abs(fim._dphys())/ref-1).max()
        if max(e2,e3)>1e-3: print("   std",e2,e3,"cond",np.linalg.cond(F))
    except np.linalg.LinAlgError as x: print("   singular; cond",np.linalg.cond(F))
print("worst",worst)
