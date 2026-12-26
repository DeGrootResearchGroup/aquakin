from s1 import *
from aquakin.study import study_results
def store():
    d=W/'store'; shutil.rmtree(d,ignore_errors=True); d.mkdir()
    (d/'flowsheet.yaml').write_text('''
format: 2
name: p
models: {asm2d: {source: shipped}}
units:
  feed: {kind: influent, model: asm2d, Q: 100, T: 293.15, composition: {SF: 1, SA: 0, SNH4: 16, SPO4: 5, SALK: 5, XS: 1, XH: 1, XPAO: 100, XPP: 38, XPHA: 0, XAUT: 1}}
  tank: {kind: cstr, model: asm2d, volume: 20.0, conditions: {T: 293.15}}
connections: [feed.out -> tank.in]
streams: {effluent: tank.out}
options: {time_unit: d}
''')
    s=study(d,'s','kind: scenarios\nscenarios:\n  base: {}\n  high: {asm2d.KMAX: 0.5}\nstreams: [effluent]\nobservables: [{stream: effluent, channels: [XPP, XPAO]}]')
    st=run_study(s); [print(w['class'],w.get('scenarios'),w['message'][:230]) for w in st.warnings]
    for f in sorted((s/'results/scenarios').glob('*/*.yaml')): 
        if 'measured' in f.name or 'streams' in f.name: print(f.parent.name,f.name,f.read_text()[:300])
T(store)
