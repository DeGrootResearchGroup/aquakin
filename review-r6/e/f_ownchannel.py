from lib import *
# decay tank: V 100 m3, Q 100 m3/d, A_in 30 g/m3, k 2 /d, start empty -> A(t)=10(1-exp(-3t))
t=np.linspace(.05,2,20); A=10*(1-np.exp(-3*t))
def go(n,chan,head,scale):
    d=project("oc"+n,"Q: 100.0, composition: {A: 30.0}")
    s=study(d,"fit",f"kind: calibrate\nfree: [decay.dec.k]\nparameters: {{decay.dec.k: 1.5}}\nobservables: [{{stream: effluent, channels: ['{chan}']}}]\ndata: data.csv\nestimate_sigma: true",data=f"t,{head}\n"+"\n".join(f"{a},{b*scale}" for a,b in zip(t,A)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); run_study(s)
    r=study_results(s)["summary"]; print(f"{head:26} k = {r['fitted']['decay.dec.k']:.4f}  at_bound={r['at_bound']} warnings={[str(x.message)[:120] for x in w]} units={r['units']['outputs']}")
go("1","A","effluent.A [kg/m3]",1e-3)
go("2","total = [A] + 0*[B]","effluent.total [kg/m3]",1e-3)
go("3","total = [A] + 0*[B]","effluent.total [m3/d]",1)
go("4","total = [A] + 0*[B]","effluent.total [nonsense]",1)
go("5","total = [A] + 0*[B]","effluent.total [g/m3]",1)
# smaller, plausible unit slip: N reported as mg/L vs ug/L is caught by nobody either
