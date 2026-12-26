from h import *
import yaml, traceback, time
def T(f):
    print('=====',f.__name__)
    try: f()
    except Exception: traceback.print_exc(limit=6)
def tank(n):
    d=W/n; shutil.rmtree(d,ignore_errors=True); shutil.copytree(C/'tpl/tank',d); return d
def newparam():
    d=tank('np'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); m=e._model
    e.add_model_parameter(m.draft,'kNew'); dr=m.draft; p=dr['parameters'][-1]; print(p); p['name']='muA'; p['value']='0.2'; p['units']='1/d'
    e.apply_model(dr); print(e.state.message,e.state.model_errors,e.state.model_general,e.state.model_dialog_open,e.state.model_dialog_error)
    e.answer_model_dialog('save','m2'); print(e.state.message); f=d/'models/m2.yaml'; print(f.read_text() if f.exists() else None)
def numbers_model():
    d=tank('nm'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1')
    for v in ['0,8','1/2','1e-1','-1','','0.8 1/d','inf']:
        dr=json.loads(json.dumps(e._model.draft)); [p.__setitem__('value',v) for p in dr['parameters'] if p['name']=='muA']
        e.apply_model(dr); print(repr(v),e.state.message[-120:],e.state.model_errors,e.state.model_general,e.state.model_dialog_open); 
        e.answer_model_dialog('cancel'); e.discard_model_edits(); e.state.message=''
def sets():
    d=tank('ps'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); print([s['value'] for s in e.state.model_sets]); 
    names=[s['value'] for s in e.state.model_sets if s['value']]
    for n in names[:3]:
        e.choose_parameter_set(n); i=e.state.model_set_info; print(n,{k:i[k] for k in i if k not in('notes','cautions')}, 'muA',e.state.model_set_values.get('muA')); print(e._check_plant())
    e.save(); print(yaml.safe_load((d/'flowsheet.yaml').read_text())['models'])
    import aquakin; p=aquakin.Plant.from_spec(d/'flowsheet.yaml'); print('run muA',float(p.default_parameters()[p.parameter_index('asm1.muA')]))
    # edit muA on top of a set
    dr=json.loads(json.dumps(e._model.draft)); print('draft muA',[p['value'] for p in dr['parameters'] if p['name']=='muA'])
    e.undo(); print('set after undo',e.doc.parameter_set('asm1'),e.state.model_set)
def dyn():
    from aquakin.study import run_study
    d=tank('dyn'); s=(d/'flowsheet.yaml').read_text(); s=s.replace('Q: 1000.0','Q: "1000 + 500*sin(2*pi*t)"'); (d/'flowsheet.yaml').write_text(s)
    st=d/'studies/a'; st.mkdir(parents=True); st.joinpath('study.yaml').write_text(yaml.safe_dump({'study':{'kind':'simulate','flowsheet':'../../flowsheet.yaml','time':{'t_span':[0,48],'t_eval':{'start':0,'stop':48,'num':49},'time_unit':'h'},'streams':['effluent'],'observables':[{'stream':'effluent','channels':['TSS','Q','T','SNH','BOD5 = 0.65*[SS] + 0.65*[XS]']}]}}))
    e=ed(d/'flowsheet.yaml'); e.refresh_studies(); r=run_study(st); e.refresh_studies(); print([(s['name'],s['state'],s['reasons']) for s in e.state.studies])
    e.show_results('a'); print(e.state.results_mode,e.state.results_stream_choices,e.state.results_stream,e.state.results_channel_choices,e.state.results_channels)
    import re
    for c in e.state.results_charts: print(type(c), re.sub('<[^>]*>',' ',str(c.get('svg',c)))[:260].replace('\n',' '))
    for s in e.state.results_stream_choices: e.choose_results_stream(s); print(s,e.state.results_channels,[re.sub(r'\s+',' ',re.sub('<[^>]*>',' ',str(c.get('svg',c))))[:120] for c in e.state.results_charts])
    print(sorted(str(p.relative_to(st)) for p in st.rglob('*.csv')));print((st/'results/measured.csv').read_text()[:400] if (st/'results/measured.csv').exists() else '')
for f in (dyn,): T(f)
