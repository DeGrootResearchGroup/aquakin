import sys,shutil,yaml,time,traceback,warnings
sys.path.insert(0,'/tmp/claude-0/s/454775769116/scratchpad/e'); import lib
from pathlib import Path as P
from lib import study
from aquakin.study import *
import aquakin,numpy as np
from aquakin.study import create_study
from aquakin.__main__ import main
from aquakin.mcp.projects import study_status
W=P('/tmp/claude-0/s/454775769116/scratchpad/i/work')
def project(name,feed,tu='d',model=lib.DECAY,flow=lib.FLOW):
    d=W/name; shutil.rmtree(d,ignore_errors=True); (d/'models').mkdir(parents=True); (d/'models/decay.yaml').write_text(model); (d/'flowsheet.yaml').write_text(flow%(feed,tu)); return d
def T(f):
    print('=====',f.__name__,flush=True); t=time.time()
    try: f()
    except Exception: traceback.print_exc(limit=5)
    print('   [%.1fs]'%(time.time()-t),flush=True)
SERIES="t,Q,A\n0,50,10\n1,50,10\n2,50,30\n3,50,10\n"
def warnlife():
    d=project('w1','series: data/feed.csv'); (d/'data').mkdir(); (d/'data/feed.csv').write_text(SERIES)
    s=study(d,'long','kind: simulate\ntime: {t_span: [0, 6], t_eval: {start: 0, stop: 6, num: 13}}\nobservables: [{stream: effluent, channels: [A]}]')
    for k in range(3):
        st=run_study(s,replace=k>0); print(k,st.state,[(w['class'],w['message'][:80]) for w in st.warnings])
    # shorten: warning goes?
    (s/'study.yaml').write_text((s/'study.yaml').read_text().replace('6]','3]').replace('stop: 6','stop: 3'))
    print('edited',check_study(s).state,check_study(s).reasons,len(check_study(s).warnings)); st=run_study(s,replace=True); print('rerun',st.state,st.warnings); main(['study','check',str(s)])
    # failing rerun
    (s/'study.yaml').write_text((s/'study.yaml').read_text().replace('[A]','[ZZ]').replace('3]','6]'))
    try: run_study(s,replace=True)
    except Exception as e: print('fail',e)
    st=check_study(s); print(st.state,st.warnings,st.notes); main(['study','check',str(s)])
def scen():
    d=project('w2','series: data/feed.csv'); (d/'data').mkdir(); (d/'data/feed.csv').write_text(SERIES)
    s=study(d,'sc','''kind: scenarios
time: {t_span: [0, 5], t_eval: {start: 0, stop: 5, num: 11}}
streams: [effluent]
scenarios:
  base: {}
  long: {influents: {feed: long.csv}}
  slow: {decay.dec.k: 0.5}
limits:
  - {stream: effluent, channel: A, max: 6, basis: mean, period: 1}
  - {stream: effluent, channel: A, max: 6, basis: max}
''',long="t,Q,A\n0,50,10\n10,50,10\n")
    st=run_study(s); print([ (w['class'],w['message'][:90],w.get('scenarios')) for w in st.warnings]); main(['study','check',str(s)])
    print((s/'results/comparison.csv').read_text()); print((s/'results/scenarios/base/compliance.csv').read_text())
    # by hand
    import scipy.integrate as si
    for nm,k,rec in (('base',2,True),('long',2,False),('slow',.5,True)):
        A=lambda t: np.interp(t,[0,1,2,3],[10,10,30,10]) if rec else 10.
        r=si.solve_ivp(lambda t,y:[0.5*(A(t)-y[0])-k*y[0]],(0,5),[0.],rtol=1e-9,atol=1e-10,max_step=.05,t_eval=np.linspace(0,5,11)); y=r.y[0]
        w=[np.trapezoid(y[i:i+3],r.t[i:i+3]) for i in range(0,10,2)]; print(nm,'max',y.max(),'daily means',np.round(w,4),'mean',np.trapezoid(y,r.t)/5)
def switch():
    # rename the model, as the editor's Apply on a shipped model does
    d=project('w3','Q: 50, composition: {A: 10}')
    t='''kind: simulate
parameters: {decay.dec.k: 1.0}
observables: [{stream: effluent, channels: [A]}]'''
    s=study(d,'st',t); e=study(d,'ev','kind: evaluate\nsimulation: st\nchannels: [A]\nlimits: [{stream: effluent, channel: A, max: 5, basis: mean}]')
    print(run_study(s).state,run_study(e).state); print((e/'results/compliance.csv').read_text())
    f=(d/'flowsheet.yaml'); (d/'models/decay2.yaml').write_text(lib.DECAY.replace('name: decay,','name: decay2,').replace('value: 2.0','value: 0.1')); f.write_text(f.read_text().replace('model: decay','model: decay2').replace('decay: {source: models/decay.yaml}','decay2: {source: models/decay2.yaml}'))
    print(check_study(s).state,check_study(s).reasons,check_study(e).state,check_study(e).reasons)
    for x in (s,e):
        try: print(run_study(x,replace=True).state)
        except Exception as ex: print('EXC',ex)
    # both names present: old model still used by another unit
if __name__=='__main__':
    for f in (scen,): T(f)
