from h import *
import yaml
e=ed(); d=W/'sbr'; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True)
f=d/'flowsheet.yaml'
f.write_text('''format: 2
name: sbr
options: {time_unit: d}
models: {asm1: {source: shipped}}
units:
  influent: {kind: influent, model: asm1, Q: 1000.0, T: 283.15, composition: {SS: 80.0, XS: 150.0, SNH: 30.0, XB_H: 20.0, SALK: 7.0}}
  tank:
    kind: sbr
    model: asm1
    feed: continuous
    phases:
      - {name: react, duration: 0.15, kla: 60.0}
      - {name: settle, duration: 0.05, settle: true}
      - {name: decant, duration: 0.05, decant: true}
    full_volume: 2000.0
    decant_flow: 5000.0
    initial_fraction: 0.4
    settling: {kind: interface, v_settle: 100.0, area: 300.0}
    conditions: {T: 283.15}
    aeration: {kind: phases, temperature_correction: true, alpha: 0.6}
connections: [influent.out -> tank.feed]
streams: {effluent: tank.effluent}
''')
import re
try: _w=e.worker.request('check_spec',spec=yaml.safe_load(f.read_text()),base_dir=str(d)); print(_w)
except Exception as x: print('CHK',x)
e.open(str(f)); print(e.state.message)
print(e.doc.units['tank'].settings['aeration'])
sel(e,'tank'); print({k:v for k,v in show(e).items() if k.startswith('aeration')})
r=setr(e,label='My tank'); e.apply_form(r); print(e.state.message, e.state.sel_errors)
print(e._check_unit('tank'))
print(e.doc.units['tank'].settings['aeration']); e.save(); print(e.state.message); print(f.read_text()[-1500:])
