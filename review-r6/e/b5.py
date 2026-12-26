from lib import *
def show(s, cols=None):
    t=read_table(s/"results/comparison.csv")
    for k,v in t.items():
        if cols is None or any(c in k for c in cols): print("  ",k,v)
@probe
def own_channel_limits():
    "limit on own channel, kg/m3 model? A 30 -> 10; half=5"
    d=project("e1","Q: 100.0, composition: {A: 30.0}")
    s=study(d,"sc","kind: scenarios\nscenarios: {x: {}, y: {decay.dec.k: 5}}\nstreams: [effluent]\nchannels: ['half = 0.5*[A]', A]\nlimits:\n  - {stream: effluent, channel: 'half = 0.5*[A]', max: 3}\n  - {stream: effluent, channel: B, max: 3}")
    run_study(s); show(s,["scen","effl","limit","compl"])
@probe
def ton_sweep():
    "Q step at t_on; mean Q over [0,10] = 100+100*(10-t_on)/10"
    d=project("e2","Q: '100+dQ*step(t-t_on)', composition: {A: 30.0}, constants: {t_on: 5.0, dQ: 100.0}")
    s=study(d,"sw","kind: scenarios\nsweep: {feed.t_on: [2, 7.3]}\nstreams: [effluent]\nchannels: [A, Q]\ntime: {t_span: [0, 10], t_eval: {start: 0, stop: 10, num: 1001}}")
    run_study(s); show(s,["scen","feed","effl"]); print("expect Q",180,127)
@probe
def ton_window():
    "short pulse & sparse default t_eval; window; does mean Q hold?  window [4,6], pulse on [5,5.1] of +1000: mean Q=100+1000*.1/2=150"
    d=project("e3","Q: '100+1000*(step(t-5)-step(t-5.1))', composition: {A: 30.0}")
    for i,te in enumerate(("","\n  t_eval: {start: 0, stop: 10, num: 11}","\n  t_eval: {start: 0, stop: 10, num: 101}")):
        s=study(d,f"sm{i}","kind: simulate\nstreams: [effluent]\ntime:\n  t_span: [0, 10]"+te)
        run_study(s); e=study(d,f"ev{i}",f"kind: evaluate\nsimulation: sm{i}\nwindow: [4, 6]\nchannels: [A, Q]")
        try: run_study(e); y=yaml.safe_load((e/"results/evaluation.yaml").read_text()); print(te,y["effluent"]["Q"],y["window"],y["notes"][-1:])
        except Exception as x: print(te,x)
@probe
def warnings_saved():
    "record ends early in scenario b"
    d=project("e4","Q: 100.0, composition: {A: 30.0}")
    s=study(d,"sc","kind: scenarios\nscenarios:\n  a: {}\n  b: {influents: {feed: storm.csv}}\n  c: {influents: {feed: storm.csv}, tank.T: 283.15}\nstreams: [effluent]\nchannels: [A, Q]\ntime: {t_span: [0, 10]}",storm="t,Q,A\n0,100,60\n4,100,60\n")
    run_study(s); print(check_study(s).warnings); show(s,["scen","effl","T"]); print(yaml.safe_load((s/"results/scenarios.yaml").read_text())["scenarios"])
@probe
def hourly_period():
    "plant on hours, period in the plant clock; load per day: Q=100/h*24*10 g=... A=30Q/(Q+200/24*... )"
    d=project("e5","Q: '100+100*step(t-24)', composition: {A: 30.0}","h")
    s=study(d,"sm","kind: simulate\nstreams: [effluent]\ninitial_state: steady\ntime: {t_span: [0, 2], time_unit: d, t_eval: {start: 0, stop: 2, num: 201}}")
    run_study(s); e=study(d,"ev","kind: evaluate\nsimulation: sm\nchannels: [A, Q]\nlimits: [{stream: effluent, channel: Q, max: 150, basis: mean, period: 1},{stream: effluent, channel: A, max: 50, basis: max}]")
    run_study(e); y=yaml.safe_load((e/"results/evaluation.yaml").read_text()); print(y["effluent"],y["time_unit"],y["window"]); print((e/"results/compliance.csv").read_text())
    A=lambda Q:30/(1+2/24*100/Q); print("expect A at Q100",A(100),"Q200",A(200), "load kg/d", (100*24*A(100)+200*24*A(200))/2/1000)
