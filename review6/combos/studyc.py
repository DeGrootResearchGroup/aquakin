"""python studyc.py <old project> <new project>: open 0.6.0's studies with the checkout, freshness, and compare every result table with the checkout's own run and with direct solves."""
import sys,os,pathlib,csv,yaml; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin.study import check_study, study_results, run_study; print(aquakin.__file__)
A,B=(pathlib.Path(x) for x in sys.argv[1:3])
def num(x):
    try: return float(x)
    except Exception: return None
def tab(f):
    R=list(csv.reader(open(f))); return R
for d in sorted((A/'studies').iterdir()):
    n=d.name
    try: print('==',n,check_study(d))
    except Exception as e: print('==',n,'CHECK EXC',repr(e)[:300])
    try: study_results(d)
    except Exception as e: print('   RESULTS EXC',repr(e)[:300])
    for f in sorted((d/'results').rglob('*')):
        g=B/'studies'/n/'results'/f.relative_to(d/'results')
        if f.is_dir(): continue
        if not g.exists(): print('   MISSING in new',f.relative_to(d)); continue
        if f.suffix=='.csv':
            a,b=tab(f),tab(g)
            if a[0]!=b[0]: print('   HEAD',f.name,set(a[0])^set(b[0]))
            w=0;W=None
            ib={h:i for i,h in enumerate(b[0])}
            for ra,rb in zip(a[1:],b[1:]):
                for h,x in zip(a[0],ra):
                    if h in ib:
                        u,v=num(x),num(rb[ib[h]])
                        if u is None or v is None:
                            if x!=rb[ib[h]]: print('   TXT',f.name,h,x[:60],rb[ib[h]][:60])
                        else:
                            r=abs(u-v)/max(abs(u),abs(v),1e-3)
                            if r>w: w,W=r,(h,u,v)
            if w>1e-4 or len(a)!=len(b): print('   CSV',f.relative_to(d/'results'),len(a),len(b),w,W)
        elif f.suffix=='.yaml':
            a,b=yaml.safe_load(open(f)),yaml.safe_load(open(g))
            def dd(a,b,p=''):
                if isinstance(a,dict) and isinstance(b,dict):
                    for k in list(a)+[k for k in b if k not in a]:
                        if k not in a or k not in b: print('   KEY',f.name,p+'/'+str(k),'only', 'old' if k in a else 'new', str((a if k in a else b)[k])[:100])
                        else: dd(a[k],b[k],p+'/'+str(k))
                elif isinstance(a,(int,float)) and isinstance(b,(int,float)) and not isinstance(a,bool):
                    if abs(a-b)>1e-4*max(abs(a),abs(b),1e-3): print('   YAML',f.name,p,a,b)
                elif a!=b and 'elapsed' not in p: print('   YAML',f.name,p,str(a)[:80],'|',str(b)[:80])
            if f.name not in('index.yaml',): dd(a,b)
# direct: the sim and its evaluation
import studyw; os.chdir(B); p=aquakin.Plant.from_spec(B/'flowsheet.yaml'); q=p.parameter_values({'asm1.muA':.6,'sp.rec':3000.,'aerobic_aeration.setpoint':1.})
ss=p.steady_state(params=q); s=p.solve((0.,2.),jnp.linspace(0,2,97),params=q,y0=ss.state)
ev=p.evaluate(s,settings=aquakin.EvaluationSettings(window=(1.,2.),indices=True,grid_factor=.1,cost_factors=aquakin.CostFactors(energy_price=.12,currency='CAD'))).as_dict()
for n in('ev_sim','ev_lean'):
    y=yaml.safe_load(open(B/'studies'/n/'results'/'evaluation.yaml'))
    print('--direct vs',n); 
    def cc(a,b,pth=''):
        if isinstance(a,dict) and isinstance(b,dict):
            for k in a:
                if k in b: cc(a[k],b[k],pth+'/'+k)
                elif n=='ev_sim' : print('  no',pth,k)
        elif isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)>1e-4*max(abs(a),abs(b),1e-9): print('  DIFF',pth,'direct',a,'study',b)
    cc(ev,y.get('evaluation',y)); print(list(y)[:12])
