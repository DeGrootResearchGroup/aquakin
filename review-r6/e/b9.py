from lib import *
import math
def at(d,t,ps=None):
    p=aquakin.Plant.from_spec(d/"flowsheet.yaml"); f=p.influents["feed"]; f=f[0] if isinstance(f,tuple) else f
    return p,f
def of(p,t):
    f=p.influents["feed"]; f=f[0] if isinstance(f,tuple) else f; s=f.at(t)
    return (float(s.Q),np.asarray(s.C).tolist(),{k:float(v) for k,v in s.scalars.items()}) if hasattr(s,"Q") else [np.asarray(x).tolist() if x is not None and not isinstance(x,dict) else x for x in s]
def ev(d,t):
    p,_=at(d,t); return of(p,t)
CASES=[
 ("h plant, pattern per day, units m3/h & degC & kg/m3","h","Q: 'Q0*(1+0.5*sin(2*pi*t))', T: '15+5*sin(2*pi*t)', composition: {A: '0.03*(1+0.5*sin(2*pi*t))'}, constants: {Q0: 10.0}, time_unit: d, units: {Q: m3/h, T: degC, A: kg/m3}",6.0,(15,45,293.15)),
 ("d plant, pattern t in h","d","Q: '240+24*t', composition: {A: 't'}, units: {t: h}",0.5,"Q per? "),
 ("d plant time_unit h","d","Q: '10+t', composition: {A: 't'}, time_unit: h",0.5,(22*24,12)),
 ("d plant time_unit h, Q in m3/d","d","Q: '240+t', composition: {A: 't'}, time_unit: h, units: {Q: m3/d}",0.5,(252,12)),
 ("units A mg/L no change","d","Q: 100.0, composition: {A: 30}, units: {A: ug/L}",0.5,(100,0.03)),
 ("min plant","min","Q: '1440*(1+t)', composition: {A: 1.0}, time_unit: d",1440.,(2,1)),
 ("const unitted L/s","d","Q: 1.0, composition: {A: 1.0}, units: {Q: L/s}",0.,(86.4,1)),
 ("const MLD","d","Q: 1.0, composition: {A: 1.0}, units: {Q: ML/d}",0.,(1000,1)),
 ("const MGD","d","Q: 1.0, composition: {A: 1.0}, units: {Q: MGD}",0.,(3785,1)),
]
for i,(n,tu,feed,t,exp) in enumerate(CASES):
    def f():
        d=project(f"i{i}",feed,tu); print("got",ev(d,t),"exp",exp)
        p=aquakin.Plant.from_spec(d/"flowsheet.yaml"); p.to_spec(d/"again.yaml"); 
        q=aquakin.Plant.from_spec(d/"again.yaml"); from aquakin.plant import spec_fingerprint
        a=yaml.safe_load((d/"again.yaml").read_text()); print("  again",{k:v for k,v in a["units"]["feed"].items() if v})
        print("  rt",of(q,t))
    f.__name__=n; probe(f)
@probe
def study_T_celsius_table():
    "T col 15 in study table"
    d=project("it","Q: 100.0, T: 293.15, composition: {A: 30.0}")
    s=study(d,"s","kind: simulate\ninfluents: {feed: a.csv}\nstreams: [effluent]\ntime: {t_span: [0, 5]}",a="t,Q,T,A\n0,100,15,30\n10,100,15,30\n"); run_study(s); print(read_results(s,"streams"))
@probe
def feedT_step_sweep():
    "sweep T_offset -10: steady tank T follows feed: A=30/(1+2*1.1^-10)=... "
    d=project("it2","Q: 100.0, T: 20.0, units: {T: degC}, composition: {A: 30.0}")
    s=study(d,"s","kind: scenarios\nsweep: {feed.T_offset: [-10, 0]}\nstreams: [effluent]\nchannels: [A, T]"); run_study(s); print(read_table(s/"results/comparison.csv")); print(30/(1+2*1.1**-10))
