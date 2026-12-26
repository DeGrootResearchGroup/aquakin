import sys, traceback, warnings, pathlib, shutil, time
import numpy as np, aquakin, yaml
from aquakin.study import *
from aquakin.study import create_study, run_study, check_study, study_results, read_results, read_table
P=pathlib.Path
def probe(f):
    print(f"\n=== {f.__name__}: {(f.__doc__ or '').strip()}", flush=True); t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: f()
        except Exception as e:
            tb=traceback.extract_tb(e.__traceback__)[-1]
            print("  !!", type(e).__name__, str(e)[:600], f"[{P(tb.filename).name}:{tb.lineno}]")
    for m in {str(x.message)[:250] for x in w if 'aquakin' in str(x.category) or issubclass(x.category,UserWarning)}: print("  ~W", m)
    print(f"  ({time.time()-t:.1f}s)", flush=True)
DECAY="""
model: {name: decay, version: "1", description: d}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 0}
  - {name: B, description: b, units: g/m3, default_concentration: 0}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: dec
    rate: "k*[A]"
    parameters:
      k: {value: 2.0, units: 1/d, bounds: [0.001, 100], temperature: {theta: 1.1, ref_T: 293.15}}
    stoichiometry: {A: -1, B: 1}
"""
FLOW="""
format: 2
aquakin: 0.6.0
name: p
models:
  decay: {source: models/decay.yaml}
units:
  feed: {kind: influent, model: decay, %s}
  tank: {kind: cstr, model: decay, volume: 100.0, input_port_names: [inlet], conditions: {T: 293.15}}
connections: ["feed.out -> tank.inlet"]
streams: {effluent: tank.out}
options: {time_unit: %s}
"""
def project(name, feed, tu="d", model=DECAY, flow=FLOW):
    d=P("/tmp/claude-0/s/454775769116/scratchpad/e/work")/name
    shutil.rmtree(d, ignore_errors=True); (d/"models").mkdir(parents=True)
    (d/"models/decay.yaml").write_text(model)
    (d/"flowsheet.yaml").write_text(flow%(feed,tu)); return d
def study(d, name, text, **files):
    s=d/"studies"/name; s.mkdir(parents=True, exist_ok=True)
    (s/"study.yaml").write_text("study:\n"+"\n".join("  "+l for l in text.strip().splitlines())+"\n")
    for f,t in files.items(): (s/f"{f}.csv").write_text(t)
    return s
