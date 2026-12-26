from lib import *
def show(s, cols=None):
    t=read_table(s/"results/comparison.csv")
    for k,v in t.items():
        if cols is None or any(c in k for c in cols): print("  ",k,v)
@probe
def constants_sweep():
    "steady A=Ain/(1+2*100/Q0): Q0=100->A0/3 , 200->A0/2; A0=30"
    d=project("c1","Q: 'Q0', composition: {A: 'A0'}, constants: {Q0: 100.0, A0: 30.0}")
    s=study(d,"sw","kind: scenarios\nsweep: {feed.Q0: [100, 200]}\nstreams: [effluent]\nchannels: [A, Q]")
    run_study(s); show(s,["scen","feed","effluent"])
@probe
def constants_and_table():
    "one scenario moves feed.Q0, other feeds from a table"
    d=project("c2","Q: 'Q0', composition: {A: 'A0'}, constants: {Q0: 100.0, A0: 30.0}")
    tab="t,Q,A\n0,100,60\n10,100,60\n"
    s=study(d,"sc","kind: scenarios\nscenarios:\n  a: {feed.Q0: 200}\n  b: {influents: {feed: storm.csv}}\nstreams: [effluent]\nchannels: [A, Q]\ntime: {t_span: [0, 10]}",storm=tab)
    run_study(s); show(s,["scen","feed","effluent"])
@probe
def constants_table_simulate():
    d=project("c3","Q: 'Q0', composition: {A: 'A0'}, constants: {Q0: 100.0, A0: 30.0}")
    s=study(d,"sc","kind: simulate\ninfluents: {feed: storm.csv}\nstreams: [effluent]\ntime: {t_span: [0, 10]}",storm="t,Q,A\n0,100,60\n10,100,60\n")
    run_study(s); print(read_results(s,"streams",stats=True)["stats"]["effluent.A"])
@probe
def plain_and_scen_table_offset():
    "T_offset param of feed that carries T, scenario a varies it, b table without T"
    d=project("c4","Q: 100.0, T: 293.15, composition: {A: 30.0}")
    s=study(d,"sc","kind: scenarios\nscenarios:\n  a: {feed.T_offset: 5}\n  b: {influents: {feed: storm.csv}}\nstreams: [effluent]\nchannels: [A, Q]\ntime: {t_span: [0, 10]}",storm="t,Q,A\n0,100,60\n10,100,60\n")
    run_study(s); show(s,["scen","feed","effluent"])
@probe
def header_units_influent_table():
    "table header A [mg/L], Q [m3/h] on day plant: 100 m3/h=2400 m3/d; A=60/(1+200/2400)=55.38"
    d=project("c5","Q: 100.0, composition: {A: 30.0}")
    s=study(d,"sc","kind: simulate\ninfluents: {feed: storm.csv}\nstreams: [effluent]\ninitial_state: steady\ntime: {t_span: [0, 10]}",storm="t [d],Q [m3/h],A [mg/L]\n0,100,60\n10,100,60\n")
    run_study(s); print(read_results(s,"streams",stats=True)["stats"]["effluent.A"])
@probe
def header_units_influent_table_t():
    "table t [h], 0..240 h"
    d=project("c6","Q: 100.0, composition: {A: 30.0}")
    s=study(d,"sc","kind: simulate\ninfluents: {feed: storm.csv}\nstreams: [effluent]\ntime: {t_span: [0, 10]}",storm="t [h],Q [m3/d],A [kg/m3]\n0,100,0.06\n120,100,0.06\n120,100,0.03\n240,100,0.03\n")
    run_study(s); r=read_results(s,"streams"); print({k:(v if not isinstance(v,dict) else {a:b[-3:] for a,b in v.items()}) for k,v in r.items() if k in('columns','t','units')})
@probe
def window_time_unit():
    "study time in hours; period limit"
    d=project("c7","Q: '100+50*step(t-1)', composition: {A: '30+30*step(t-1)'}")
    s=study(d,"sim","kind: simulate\nstreams: [effluent]\ninitial_state: steady\ntime: {t_span: [0, 48], time_unit: h, t_eval: {start: 0, stop: 48, num: 481}}")
    run_study(s); r=read_results(s,"streams",columns=["effluent.A","effluent.Q"]); 
    t=np.array(r["t"]) if "t" in r else None; print({k:str(v)[:200] for k,v in r.items()})
    e=study(d,"ev","kind: evaluate\nsimulation: sim\nwindow: [0, 24]\nchannels: [A, Q]\nlimits:\n  - {stream: effluent, channel: A, max: 100, basis: mean, period: 24}\n  - {stream: effluent, channel: A, max: 20, basis: time_above}")
    run_study(e); print((e/"results/compliance.csv").read_text()); print((e/"results/evaluation.yaml").read_text()[:900])
