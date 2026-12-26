from lib import *
feed="Q: '100+dQ*step(t-t_on)', composition: {A: 30.0}, constants: {t_on: 1.0, dQ: 100.0}"
from scipy.integrate import solve_ivp
def ex(t,k=2.,ton=1.0,dQ=100.):
    f=lambda x,y,q:[q/100*(30-y[0])-k*y[0]]
    a=solve_ivp(f,(0,ton),[0.],args=(100.,),rtol=1e-10,atol=1e-10,dense_output=True); b=solve_ivp(f,(ton,5),a.y[:,-1],args=(100.+dQ,),rtol=1e-10,atol=1e-10,dense_output=True)
    return np.where(t<=ton,a.sol(np.minimum(t,ton))[0],b.sol(np.maximum(t,ton))[0])
t=np.linspace(0.1,2,20); tab="t,effluent.A\n"+"\n".join(f"{a},{b}" for a,b in zip(t,ex(t)))
@probe
def fit_ton():
    "refused by name"
    d=project("s1",feed); s=study(d,"c","kind: calibrate\nfree: [feed.t_on, decay.dec.k]\nobservables: [{stream: effluent, channels: [A]}]\ndata: data.csv\nsigma: 0.05",data=tab); run_study(s)
@probe
def fit_dQ():
    "k=2,dQ=100"
    d=project("s2",feed); s=study(d,"c","kind: calibrate\nfree: [feed.dQ, decay.dec.k]\nparameters: {feed.dQ: 60, decay.dec.k: 1.5}\nobservables: [{stream: effluent, channels: [A]}]\ndata: data.csv\nsigma: 0.05",data=tab); run_study(s); print((s/"results/fit.yaml").read_text()[:200])
@probe
def profile_ton():
    d=project("s3",feed); s=study(d,"p","kind: profile\nfree: [feed.t_on, decay.dec.k]\nprofile: feed.t_on\ngrid: [0.8, 0.9, 0.95, 1.0, 1.05, 1.1]\nobservables: [{stream: effluent, channels: [A]}]\ndata: data.csv\nsigma: 0.5",data=tab); run_study(s); print((s/"results/profile.csv").read_text(),(s/"results/profile.yaml").read_text())
@probe
def fisher_ton():
    d=project("s4",feed)
    for free in ("feed.t_on","feed.dQ"):
        s=study(d,"f"+free[-2:],f"kind: fisher\nfree: [{free}, decay.dec.k]\nobservables: [{{stream: effluent, channels: [A]}}]\nt_obs: {{start: 2.4, stop: 48, num: 20}}\ntime_unit: h\nsigma: 0.05"); 
        try: run_study(s); print((s/"results/summary.yaml").read_text())
        except Exception as e: print(type(e).__name__,str(e)[:300])
    h=1e-4; J=np.stack([(ex(t,dQ=100+h*100)-ex(t,dQ=100-h*100))/(2*h*100),(ex(t,k=2+h)-ex(t,k=2-h))/(2*h)],1)/0.05; tt=np.linspace(.1,2,20); print("expected std dQ,k",np.sqrt(np.diag(np.linalg.inv(J.T@J))))
@probe
def reactor_hdr():
    "batch A=A0 exp(-2t) d; data in t [h], A [kg/m3]; study time_unit min"
    d=project("s5",feed); tt=np.linspace(.05,1,12)
    dat="t [h],A [kg/m3]\n"+"\n".join(f"{a*24},{30*np.exp(-2*a)/1000}" for a in tt)
    for tu in ("","time_unit: min\n"):
        s=study(d,"r"+str(len(tu)),"kind: calibrate\nreactor: {model: ../../models/decay.yaml, conditions: {T: 293.15}}\nexperiments:\n  - {data: run1.csv, initial: {A: 30.0}}\nobserved: [A]\nfree: [dec.k]\nparameters: {dec.k: 1.0}\n"+tu+"sigma: 0.05\nlaplace: true",run1=dat); run_study(s); print((s/"results/fit.yaml").read_text()[:130]); r=read_results(s,"fitted"); print(r["time_unit"],r["t"][:2],r["units"],{k:v[:2] for k,v in r["columns"].items()}); 
        r=read_results(s,"data"); print(r["time_unit"],r["t"][:2],r["units"],{k:v[:2] for k,v in r["columns"].items()})
    J=-tt*30*np.exp(-2*tt)/.05; print("std exp",1/np.sqrt((J**2).sum()))
@probe
def design_tu():
    "optimal single time for k of exp decay with const sigma: t=1/k=0.5 d = 12 h"
    d=project("s6",feed); s=study(d,"de","kind: design\nreactor: {model: ../../models/decay.yaml}\nexperiments: [{initial: {A: 30.0}, t_obs: [5]}]\nobserved: [A]\nfree: [dec.k]\nsigma: 0.05\ntime_unit: h\ntime_bounds: [1, 40]"); run_study(s); print((s/"results/design.yaml").read_text())
