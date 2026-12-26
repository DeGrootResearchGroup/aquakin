from lib import *
# calibrate study data header combos; decay CSTR transient: feed A 30, Q100,V100,k=2 -> A(t)=Ass(1-exp(-(Q/V+k)t))
feed="Q: 100.0, composition: {A: 30.0}"
def Aex(t,Q=100.,k=2.0,A0=30.): return A0*Q/100/(Q/100+k)*(1-np.exp(-(Q/100+k)*t))
rng=np.random.default_rng(0)
def calib(name,tu,feedtxt,tab,extra="",sigma="sigma: 0.05",chan="[A]",show=True,**f):
    d=project(name,feedtxt,tu); s=study(d,"fit",f"kind: calibrate\nfree: [decay.dec.k]\nobservables: [{{stream: effluent, channels: {chan}}}]\ndata: data.csv\n{sigma}\nparameters: {{decay.dec.k: 1.2}}\n{extra}",data=tab,**f)
    run_study(s); r=study_results(s); print({k:v for k,v in r.items() if k in("parameters","fit","summary","free")} or list(r)); print((s/"results/fit.yaml").read_text()[:900]); return s
t=np.linspace(0.05,2,20)
@probe
def base():
    "k=2 expect; std by hand"
    s=calib("k1","d",feed,"t,effluent.A\n"+"\n".join(f"{a},{b}" for a,b in zip(t,Aex(t))),"laplace: true")
    print((s/"results/parameters.yaml").read_text()[:300])
@probe
def hourly_header():
    "data t [h], A [kg/m3], study time_unit absent"
    s=calib("k2","d",feed,"t [h],effluent.A [kg/m3]\n"+"\n".join(f"{a*24},{b/1000}" for a,b in zip(t,Aex(t))))
    print((s/"results/fitted.csv").read_text()[:200])
@probe
def study_tu_h():
    "study time_unit h; header none -> hours"
    s=calib("k3","d",feed,"t,effluent.A\n"+"\n".join(f"{a*24},{b}" for a,b in zip(t,Aex(t))),"time_unit: h")
    print((s/"results/fitted.csv").read_text()[:200]); r=read_results(s,"fitted"); print(r["t"][:3],r.get("time_unit"),r["units"])
@probe
def study_tu_h_header_d():
    s=calib("k4","d",feed,"t [d],effluent.A\n"+"\n".join(f"{a},{b}" for a,b in zip(t,Aex(t))),"time_unit: h\nt_span: [0, 48]")
    print((s/"results/fitted.csv").read_text()[:200])
@probe
def hourly_plant():
    "plant on hours: Q 100/24 m3/h; model k 1/d; expect k=2"
    s=calib("k5","h",f"Q: {100/24}, composition: {{A: 30.0}}","t [d],effluent.A\n"+"\n".join(f"{a},{b}" for a,b in zip(t,Aex(t))))
@probe
def header_expr_channel():
    "channel expression 'tot = [A]+[B]' data header 'effluent.tot [mg/L]'; also Q channel m3/h"
    d=project("k6",feed); 
    dat="t,effluent.frac [kg/m3]\n"+"\n".join(f"{a},{b*0.5/1000}" for a,b in zip(t,Aex(t)))
    s=calib("k6","d",feed,dat,chan="['frac = 0.5*[A]']")
@probe
def blank_cells():
    "a missing sample in one of two channels (blank cell)"
    A=Aex(t); B=10-A*0  # B arbitrary
    rows=[f"{a},{b if i%2 else ''},{b}" for i,(a,b) in enumerate(zip(t,A))]
    s=calib("k7","d",feed,"t,effluent.A,effluent.tot\n"+"\n".join(rows),chan="[A, 'tot = [A]']",sigma="sigma: [0.05, 0.05]")
@probe
def unsorted_dupt():
    "duplicate times (replicates)"
    tt=np.repeat(t,2); s=calib("k8","d",feed,"t,effluent.A\n"+"\n".join(f"{a},{b}" for a,b in zip(tt,Aex(tt))))
@probe
def profile_ref():
    d=project("k9",feed); s=study(d,"p","kind: profile\nfree: [decay.dec.k]\nprofile: decay.dec.k\ngrid: {start: 1.9, stop: 2.1, num: 41}\nobservables: [{stream: effluent, channels: [A]}]\ndata: data.csv\nsigma: 0.05",data="t [h],effluent.A [kg/m3]\n"+"\n".join(f"{a*24},{b/1000}" for a,b in zip(t,Aex(t))))
    run_study(s); print((s/"results/profile.yaml").read_text())
    dk=1e-5; J=(Aex(t,k=2+dk)-Aex(t,k=2-dk))/(2*dk); sd=0.05/np.sqrt((J**2).sum()); print("expected ci", 2-1.96*sd,2+1.96*sd,"sd",sd)
