"""Reactor calibrate studies: sigma forms, header units, encodings, decimal commas, two experiments in different units. RIGHT: SciPy on the closed form."""
import warnings,tempfile,shutil,sys,yaml,csv,numpy as np,aquakin
from pathlib import Path
from scipy.optimize import least_squares
from aquakin.study import run_study
warnings.simplefilter('ignore'); print(aquakin.__file__); R=Path(tempfile.mkdtemp())/'p'; (R/'studies').mkdir(parents=True)
(R/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: mol/m3, default_concentration: 10.0},{name: B, units: mol/m3, default_concentration: 0.0}]
parameters: {k: {value: 0.3, units: 1/d, transform: positive_log, bounds: [0.001, 50.0]}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 1}}]
''')
t=np.array([.5,1.,2.,3.,5.]); rng=np.random.default_rng(1)
def f(k,a): A=a*np.exp(-k*t); return np.c_[A,a-A]
Y=[f(.5,10.)+rng.normal(0,[.2,.6],(5,2)),f(.5,6.)+rng.normal(0,[.2,.6],(5,2))]
def right(sig,n):   # sig: (2,) or per experiment list, mol/m3
    S=[np.broadcast_to(s,2) for s in (sig if isinstance(sig,list) else [sig]*n)]
    r=least_squares(lambda x:np.concatenate([((f(np.exp(x[0]),(10.,6.)[i])-Y[i])/S[i]).ravel() for i in range(n)]),[np.log(.3)],xtol=1e-14,ftol=1e-14)
    return float(np.exp(r.x[0])),float(np.exp(r.x[0])/np.sqrt((r.jac**2).sum()))
F={'mol/m3':1,'mmol/L':1,'umol/L':1e3,'mol/L':1e-3,'kmol/m3':1e-3,None:1}
n=0
def go(tag,heads,sigma,rs,style='std',enc='utf-8',nl='\n',tu=None,runs=1,**kw):
    global n; n+=1; d=R/f'studies/s{n}'; d.mkdir(); ex=[]
    for i in range(runs):
        h=heads[i] if isinstance(heads,list) else heads; cols=[t*(24 if tu=='h' else 1)]+[Y[i][:,j]*F[h[j]] for j in (0,1)]
        head=['t'+(f' [{tu}]' if tu else '')]+[s+(f' [{u}]' if u else '') for s,u in zip('AB',h)]
        sep,dec=(';',',') if style=='comma' else (',','.')
        txt=nl.join([sep.join(head)]+[sep.join(repr(float(x)).replace('.',dec) for x in row) for row in zip(*cols)])+nl
        (d/f'run{i+1}.csv').write_bytes(txt.encode(enc)); ex.append({'data':f'run{i+1}.csv','initial':{'A':(10.,6.)[i]}})
    s=dict(kind='calibrate',reactor={'model':'../../m.yaml'},experiments=ex,observed=['A','B'],free=['k'],laplace=True,use_priors=False,**kw)
    if sigma is not None: s['sigma']=sigma
    (d/'study.yaml').write_text(yaml.safe_dump({'study':s}))
    try:
        run_study(d); q=yaml.safe_load((d/'results'/'fit.yaml').read_text()) if (d/'results/fit.yaml').exists() else {x.name for x in (d/'results').iterdir()}
        import itertools
        got=(q['fitted']['k'],q['std']['k']) if 'fitted' in q else q
    except Exception as e: got=type(e).__name__+' '+str(e)[:260]
    w=right(rs,runs) if rs is not None else 'refused?'
    bad='' if isinstance(got,tuple) and rs is not None and abs(got[0]/w[0]-1)<2e-3 and abs(got[1]/w[1]-1)<.03 else '<<<'
    print(f'{tag:38} GOT {got} RIGHT {w} {bad}',flush=True); return d
if __name__=='__main__':
    a=np.array
    d=go('no units, one sigma',(None,None),.2,.2)
    if '-v' in sys.argv: print({p.name:p.read_text()[:700] for p in (d/'results').glob('*.yaml')}); sys.exit()
    go('no units, list',(None,None),[.2,.6],a([.2,.6]))
    go('A umol/L, B none; list',('umol/L',None),[200.,.6],a([.2,.6]))
    go('A mol/L, B umol/L; list',('mol/L','umol/L'),[2e-4,600.],a([.2,.6]))
    go('both umol/L, one sigma',('umol/L','umol/L'),300.,.3)
    go('A umol/L, one sigma 0.5 for both',('umol/L',None),.5,a([5e-4,.5]))
    go('two experiments, different units',[('umol/L',None),(None,'mol/L')],[.2,.6],[a([2e-4,.6]),a([.2,600.])],runs=2)
    go('hours header',(None,None),.2,.2,tu='h')
    go('decimal comma, semicolons, units',('umol/L','mol/L'),[200.,6e-4],a([.2,.6]),style='comma')
    go('BOM',('umol/L',None),[200.,.6],a([.2,.6]),enc='utf-8-sig')
    go('BOM, decimal comma, CRLF',('umol/L',None),[200.,.6],a([.2,.6]),enc='utf-8-sig',nl='\r\n',style='comma')
    go('CRLF',(None,None),.2,.2,nl='\r\n')
    go('UTF-16',(None,None),.2,None,enc='utf-16')
    go('estimate',('umol/L',None),None,None,estimate_sigma=True)
    go('estimate, no units',(None,None),None,None,estimate_sigma=True)
