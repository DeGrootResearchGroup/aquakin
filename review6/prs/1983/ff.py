"""forward_fast and default solve against a tight default solve (reference), and S against the simultaneous corrector and FD."""
from common import *
from pl import PL
M=SIDE=='main'
RX=run
def run(name,f,rep=True):
    if M and any(q in name for q in('ref','simult','default','no err')): return None
    return RX(name,f,rep)
for n in sys.argv[1:]:
    P,y0,p=PL[n][0](); T=PL[n][1]; te=jnp.linspace(0,T,9)
    ref=run(f"{n} ref default rtol1e-9",lambda:P.solve((0.,T),te,p,y0=y0,rtol=1e-9 if n[:4]!="bsm2" else 1e-7,integrator=I()).state,rep=False)
    for rt,at in((1e-4,1e-3),(1e-6,None),(1e-8,None)):
        if rt==1e-8 and n in("bsm2","bsm1storm"): continue
        a=run(f"{n} ff rtol{rt:g}",lambda:P.solve((0.,T),te,p,y0=y0,rtol=rt,atol=at,forward_fast=True,integrator=I()).state)
        if rt==1e-6: d=run(f"{n} default rtol{rt:g}",lambda:P.solve((0.,T),te,p,y0=y0,rtol=rt,atol=at,integrator=I()).state)
        A=np.maximum(1e-3*rt/1e-4,0)
        print("    err in units of (1e-3*rtol/1e-4 + rtol*|y|): ff",err(a,ref,rt,A), "default" if rt==1e-6 else "", err(d,ref,rt,A) if rt==1e-6 else "",flush=True)
    kin=[x for x in P.parameter_names() if any(q in x for q in("mu_H","muH","mu_A","muA","q_PP","qPP","k_dis"))][:2] or P.parameter_names()[:2]
    T2=T/2; te2=te[:5]
    print("  wrt",kin)
    ss={}
    for rt in(1e-4,1e-6):
        for c in("staggered","simultaneous"):
            if c=="simultaneous" and n[:4]=="bsm2" : continue
            ss[rt,c]=run(f"{n} S {c} rtol{rt:g}",lambda:P.solve_sensitivity(p,kin,t_span=(0.,T2),t_eval=te2,y0=y0,settings=PS(rtol=rt,corrector=c))[2])
    ss["noctl"]=run(f"{n} S no err ctl",lambda:P.solve_sensitivity(p,kin,t_span=(0.,T2),t_eval=te2,y0=y0,settings=PS(rtol=1e-6,sens_error_control=False,factormax=3.))[2],rep=False)
    if M: continue
    fd=[]
    for k in kin:
        i=P.parameter_index(k); h=1e-4*float(p[i]); f=lambda q:np.asarray(P.solve((0.,T2),te2,q,y0=y0,rtol=1e-9 if n[:4]!="bsm2" else 1e-7,integrator=I()).state)
        fd.append((f(p.at[i].add(h))-f(p.at[i].add(-h)))/(2*h))
    fd=np.stack(fd,-1); OUT[f"{n} FD"]=(fd,[],0)
    for k,s in ss.items():
        if s is not None: print("    S vs FD",k,[f"{np.linalg.norm(s[...,j]-fd[...,j])/np.linalg.norm(fd[...,j]):.2e}" for j in range(2)],"max entry",[f"{np.max(np.abs(s[...,j]-fd[...,j]))/np.max(np.abs(fd[...,j])):.2e}" for j in range(2)],flush=True)
save("ff_"+"_".join(sys.argv[1:]))
