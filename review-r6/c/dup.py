from h import *
import yaml,time
d=W/'dup'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(C/'tpl/tank',d)
e=ed(d/'flowsheet.yaml'); e.refresh_studies(); e.new_study(); e.set_study_kind('scenarios',{}); dr=json.loads(json.dumps(e.state.study_draft))
R=lambda n,v:{'name':n,'values':[{'name':a,'value':b} for a,b in v],'influents':[]}
dr['scenarios']=[R('base',[]),R('small',[('tank.kla','30')]),R('small',[('tank.kla','60')]),R('noname',[('','10')])]
e.save_study_dialog('sc','scenarios',dr); print(e.state.message,'| error:',repr(e.state.study_error)); print((d/'studies/sc/study.yaml').read_text())
e.run_study('sc')
for _ in range(400):
    if any(s['has_results'] for s in e.state.studies): break
    time.sleep(.5)
print([(s['name'],s['state'],s['reasons'],s['warned']) for s in e.state.studies]); 
import csv; t=list(csv.reader(open(d/'studies/sc/results/comparison.csv'))); [print(r[:6]) for r in t[:14]]
