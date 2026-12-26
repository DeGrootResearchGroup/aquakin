from lib import *
from aquakin.plant import *
model=aquakin.load_model("asm1",parameter_set="bsm")
def works(f,tu):  # f: hours per clock unit factor: per-day value / f
    feed=InfluentExpression(model,Q=f"Qm/{f}*(1+0.3*sin(2*pi*t/{f}))",time_unit=tu,composition={"SI":30.,"SS":70.,"XI":50.,"XS":200.,"XB_H":30.,"SNH":f"30+10*sin(2*pi*t/{f}-0.5)","SND":7.,"XND":10.,"SALK":7.},T=288.15,constants={"Qm":4000.0})
    p=aquakin.Plant("works",time_unit=tu)
    p.add_unit(aquakin.CSTRUnit("aeration",model,volume=3000.,input_port_names=["feed","ras"],conditions={"T":288.15},aeration=aquakin.Aeration(kla=200./f)))
    p.add_unit(DosingUnit("dose",model,flow=2.0/f,reagent=Reagent(model,{"SS":400000.0}))) if False else None
    p.add_unit(IdealClarifier("clarifier",model,underflow_Q=4100./f)); p.add_unit(SetpointSplitter("split",model,{"ras":4000./f},remainder_port="was"))
    p.add_influent("feed",feed,to="aeration.feed"); p.connect("aeration","clarifier"); p.connect("clarifier.underflow","split"); p.connect("split.ras","aeration.ras")
    p.register_stream("effluent","clarifier.overflow"); p.register_stream("wastage","split.was"); p.register_stream("ras","split.ras"); return p
res={}
for tu,f in (("d",1),("h",24),("min",1440)):
    d=P("work/clk")/tu; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); works(f,tu).to_spec(d/"flowsheet.yaml")
    s=study(d,"sc",f"""kind: scenarios
initial_state: steady
scenarios: {{base: {{}}, big: {{feed.Qm: 5000}}, winter: {{feed.T_offset: -5}}}}
streams: [effluent]
indices: true
channels: [COD, TKN, TN, TSS, SNH, Q, T, BOD]
grid_factor: 0.4
costs: {{energy_price: 0.12, sludge_disposal_price: 0.35, ghg_price: 0.05, currency: CAD}}
aeration_system: {{depth: 4.5}}
time: {{t_span: [0, {2*f}], t_eval: {{start: 0, stop: {2*f}, num: 193}}}}
window: [{0.5*f}, {2*f}]
limits:
  - {{stream: effluent, channel: SNH, max: 1, basis: max}}
  - {{stream: effluent, channel: SNH, max: 0.4, basis: time_above, allowed: 0.2}}
  - {{stream: effluent, channel: TN, max: 30, basis: mean, period: {0.5*f}}}
  - {{stream: effluent, channel: SNH, max: 1, basis: percentile, q: 90}}""")
    @probe
    def clk():
        run_study(s); res[tu]=read_table(s/"results/comparison.csv"); res[tu+"u"]=yaml.safe_load((s/"results/scenarios.yaml").read_text())["units"]
        if tu=="d": print(yaml.safe_load((s/"results/scenarios/base/evaluation.yaml").read_text())["notes"])
a=res["d"]
for k,v in a.items():
    if any(res[q].get(k) is None for q in ("h","min")): print("MISSING",k,v,[res[q].get(k) for q in ("h","min")]); continue
    if None in v: print(k,v,res["h"][k]); continue
    row=[v]+[res[q].get(k) for q in("h","min") if q in res]
    num=isinstance(v[0],float); 
    bad = num and any(abs(x-y)>1e-4*max(abs(x),1e-9) for r in row[1:] for x,y in zip(v,r)) or (not num and any(r!=v for r in row[1:]))
    print("DIFF" if bad else "ok  ",k,[f"{x:.5g}" if isinstance(x,float) else x for r in (row if bad else row[:1]) for x in r],a and res["du"].get(k),res["hu"].get(k) if "hu" in res else "")
