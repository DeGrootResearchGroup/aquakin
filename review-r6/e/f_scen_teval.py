from lib import *
def show(s, cols=None):
    t=read_table(s/"results/comparison.csv")
    for k,v in t.items():
        if cols is None or any(c in k for c in cols): print("  ",k,v)
storm="t,Q,A\n0,100,30\n5,100,30\n5,300,90\n8,300,90\n8,100,30\n14,100,30\n"
dry="t,Q,A\n0,100,30\n14,100,30\n"
Y="""kind: scenarios
influents: {feed: dry_weather.csv}
scenarios:
  dry: {}
  storm:
    influents: {feed: storm.csv}
initial_state: steady
time:
  t_span: [0, 14]%s
streams: [effluent]
channels: [A, Q]
limits:
  - {stream: effluent, channel: A, max: 20, basis: max}
  - {stream: effluent, channel: A, max: 20, basis: time_above}"""
@probe
def docs_example():
    "storm days 5-8: Q 300, A_in 90 -> A tends to 90/(1+200/300)=54; dry 10. mean Q=100+200*3/14=142.9"
    for i,x in enumerate(("","\n  t_eval: {start: 0, stop: 14, num: 1345}")):
        d=project(f"f{i}","Q: 100.0, composition: {A: 30.0}")
        s=study(d,"sc",Y%x,storm=storm,dry_weather=dry); run_study(s); print("t_eval" if x else "docs' own time block"); show(s,["scen","effl","limit","compl"]); print("  warnings",check_study(s).warnings)
        print(yaml.safe_load((s/"results/scenarios/storm/evaluation.yaml").read_text())["notes"])
@probe
def range_warning():
    d=project("f3","Q: 100.0, composition: {A: 30.0}")
    s=study(d,"sc","kind: scenarios\nscenarios:\n  a: {}\n  b: {influents: {feed: storm.csv}}\nstreams: [effluent]\nchannels: [A, Q]\ntime: {t_span: [0, 20]}",storm=storm.replace("14,100,30","14,200,60"))
    run_study(s); print(check_study(s).warnings)
