from h import *
import yaml
from aquakin_ui.study_form import *
w=InProcessWorker(); form=w.request('study_form')
for k in form['kinds']: print(k['kind'],k['fields'],'req',k['required'])
print({n:f['type'] for n,f in form['fields'].items()})
print({n:{k:v for k,v in f.items() if k not in('help','label','type')} for n,f in form['fields'].items() if set(f)-{'help','label','type','default'}})
def rt(st):
    s=study_from(form,st['kind'],json.loads(json.dumps(draft_for(form,st['kind'],st)))); 
    for k in set(st)|set(s):
        if st.get(k)!=s.get(k): print('  DIFF',st['kind'],k,st.get(k),'->',s.get(k))
common=dict(parameters={'asm1.muH':3.123456789012345,'asm1.x':1e-12},influents={'influent':'a.csv'},initial_state='steady')
rt(dict(kind='simulate',**common,time={'t_span':[0,14],'t_eval':[0,1.5,2],'time_unit':'h'},streams=['effluent'],states=['tank1'],boundaries=False,observables=[{'stream':'effluent','channels':['SNH',{'measure':'BOD','weights':{'SS':1.0},'flow':1.0},{'measure':'BOD','weights':{'SS':.65}}]}],integrator={'rtol':1e-7,'colored_jacobian':False,'order':3}))
rt(dict(kind='evaluate',simulation='s',window=[7,14],channels=['TN'],indices=True,limits=[{'stream':'effluent','channel':'TN','max':18.0,'basis':'fraction','allowed':.05,'period':1.0,'q':.9}],costs={'currency':'CAD','energy_price':.1},grid_factor=0.0,aeration_system={'depth':4.0,'sote':.2},do_saturation=8.5,digester_feed_T_C=14.0))
rt(dict(kind='scenarios',**common,scenarios={'a':{'asm1.muH':3.0,'influents':{'influent':'b.csv'}},'b':{}},sweep={'asm1.bH':{'start':0.1,'stop':0.3,'num':3}}))
rt(dict(kind='calibrate',free=['asm1.muH'],data='d.csv',sigma=[1.0,.5],relative_sigma=True,sigma_floor=.1,transforms={'asm1.muH':'none'},laplace=True,use_priors=True,n_starts=3,time_unit='h'))
rt(dict(kind='rank',free=['asm1.muH'],t_obs=[1.0,2.0],candidates=[{'name':'a','sigma':[1.0,2.0],'observables':[{'stream':'e','channels':['SNH','TN']}],'relative_sigma':True}],base={'name':'b','sigma':1.0,'observables':[{'stream':'e'}]},criterion='E'))
def d(kind,**kv):
    dr=draft_for(form,kind,None); dr.update(kv)
    try: s=study_from(form,kind,dr); print(kind,kv,'\n  =>',{k:s.get(k) for k in kv})
    except Exception as x: print(kind,kv,'\n  ERR',x)
R=lambda n,v,i=[]:{'name':n,'values':[{'name':a,'value':b} for a,b in v],'influents':i}
d('scenarios',scenarios=[R('high',[('asm1.muH','6')]),R('high',[('asm1.muH','8')])])
d('scenarios',scenarios=[R('high',[('asm1.muH','6'),('asm1.muH','8')])])
d('scenarios',scenarios=[R('high',[('','8')])])
d('simulate',parameters=[{'name':'asm1.muH','value':'6'},{'name':'asm1.muH','value':'8'},{'name':'','value':'8'}])
d('scenarios',sweep=[{'name':'asm1.muH','mode':'list','list':'1 2','start':'','stop':'','num':''}])
d('scenarios',sweep=[{'name':'asm1.muH','mode':'list','list':'1,2','start':'','stop':'','num':''}])
d('scenarios',sweep=[{'name':'asm1.muH','mode':'list','list':'1,2,3','start':'','stop':'','num':''},{'name':'asm1.muH','mode':'list','list':'4, 5','start':'','stop':'','num':''}])
d('evaluate',costs=[{'name':'energy_price','value':'0,1'}],limits=[{'stream':'e','channel':'TN','max':'18','basis':'mean','period':'','q':'','allowed':''}])
d('simulate',observables=[{'stream':'','channels':['SNH'],'measures':{}}])
d('simulate',time={'dynamic':True,'start':'0','stop':'14','every':{'mode':'list','start':'','stop':'','num':'','list':'1,234.5'},'unit':''})
