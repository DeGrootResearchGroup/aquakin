from h import *
from aquakin_ui import model_form as mf_
import aquakin, numpy as np, re
BASE='''
model: {name: basem, version: "1", description: b}
conserved_for: [COD, N]
species:
  - {name: S, units: g_COD/m3, default_concentration: 100, phase: soluble, composition: {COD: 1.0, N: 0.03}}
  - {name: X, units: g_COD/m3, default_concentration: 500, phase: particulate, composition: {COD: 1.0, N: 0.08}}
  - {name: O2, units: g_O2/m3, default_concentration: 2, phase: soluble, composition: {COD: -1.0}}
  - {name: NH, units: g_N/m3, default_concentration: 20, phase: soluble, composition: {N: 1.0}}
conditions: [{name: T, units: K, default: 293.15}]
parameters:
  mu: {value: 4.0, units: 1/d}
  Y: {value: 0.6, units: g_COD/g_COD}
  b: {value: 0.3, units: 1/d}
  i_NS: {value: 0.03, units: g_N/g_COD}
  i_NX: {value: 0.08, units: g_N/g_COD}
expressions:
  gro: "mu*monod([S],20)*[X]"
reactions:
  - {name: growth, rate: "gro", stoichiometry: {X: 1, S: "-1/Y", O2: auto, NH: auto}}
  - {name: decay, rate: "b*[X]", stoichiometry: {X: -1, S: "0.92", O2: auto, NH: auto}}
'''
FS='''
format: 2
aquakin: 0.6.0
name: p
models:
  varm: {source: models/varm.yaml, parameters: {b: 0.5, Y: 0.5}}
units:
  feed: {kind: influent, model: varm, Q: 50, composition: {S: 300, NH: 30, O2: 2}}
  tank: {kind: cstr, model: varm, volume: 100.0, input_port_names: [inlet], conditions: {T: 293.15}, aeration: {kla: 200, species: O2, do_sat: 9.0}}
connections: ["feed.out -> tank.inlet"]
streams: {effluent: tank.out}
options: {time_unit: d}
'''
def mk(n):
    d=W/n; shutil.rmtree(d,ignore_errors=True); (d/'models').mkdir(parents=True); (d/'models/basem.yaml').write_text(BASE)
    (d/'models/varm.yaml').write_text('model: {name: varm, extends: ./basem.yaml}\nparameters:\n  mu: {value: 5.0}\nreactions:\n  - {name: decay, stoichiometry: {S: 0.9}}\n'); (d/'flowsheet.yaml').write_text(FS); return d
def S(m,p=None): return np.round(np.asarray(m.compute_stoich(m.default_parameters() if p is None else p)),6)
def cell(dr,rn,s,v): [c for r in dr['reactions'] if r['name']==rn for c in r['stoichiometry'] if c['species']==s][0]['value']=v
def variant():
    d=mk('var'); e=ed(d/'flowsheet.yaml'); print(e.state.message,chk(e)); e.open_model('varm'); print({p['name']:p['value'] for p in e._model.draft['parameters']},e.state.model_own_values); print(e.state.model_values)
    for edits in ([('growth','O2','-0.7')],[('growth','O2','auto'),('decay','S','0.8*Y')],[('decay','NH','')],[('decay','NH','auto'),('growth','NH','-i_NX+i_NS/Y')],[('decay','S','')],[('growth','S','auto')],[('growth','S','-1/Y')],[('decay','S','0.9')]):
        dr=json.loads(json.dumps(e._model.draft)); [cell(dr,*x) for x in edits]; e.state.message=''; e.apply_model(dr); 
        if e.state.model_dialog_open: print('  dlg',e.state.model_dialog_warning,e.state.model_dialog_error); e.answer_model_dialog('save')
        m=aquakin.load_model_from_file(d/'models/varm.yaml'); print(edits,'|',e.state.message[:60],e.state.model_general,e.state.model_errors); print('  ',S(m).tolist()); print('   page',{k:{a:b for a,b in v.items() if b} for k,v in e.state.model_values.items()})
        if e.state.model_errors or e.state.model_general: e.discard_model_edits()
    print((d/'models/varm.yaml').read_text()); print(yaml.safe_load((d/'flowsheet.yaml').read_text())['models'])
def params():
    d=mk('par'); e=ed(d/'flowsheet.yaml'); e.open_model('varm'); dr=json.loads(json.dumps(e._model.draft))
    for p in dr['parameters']:
        if p['name']=='Y': p['value']='0.65'
        if p['name']=='mu': p['value']='6'
    e.apply_model(dr); print(e.state.message, e.state.model_dialog_open); print((d/'models/varm.yaml').read_text(),yaml.safe_load((d/'flowsheet.yaml').read_text())['models'])
    P=aquakin.Plant.from_spec(d/'flowsheet.yaml'); v=dict(zip(P.parameter_names(),np.asarray(P.default_parameters()))); print({k:float(x) for k,x in v.items() if k.startswith('varm')})
    # steady state vs hand-solved
    r=P.steady_state(); print(float(r.residual_norm) if hasattr(r,'residual_norm') else '', r.stream('effluent').C if hasattr(r,'stream') else r)
    from scipy.optimize import fsolve
    mu,Y,b,iS,iX=6,.65,.5,.03,.08
    def f(z):
        s,x,o,n=z; g=mu*s/(20+s)*x; dd=b*x; D=.5
        return [D*(300-s)-g/Y+.9*dd, -D*x+g-dd, D*(2-o)+200*(9-o)-(1/Y-1)*g-(1-.9)*dd, D*(30-n)-(iX-iS/Y)*g+(iX-.9*iS)*dd]
    print('hand',fsolve(f,[4,100,8,20]))
if __name__=="__main__":
    for f in (variant,params): T(f)
