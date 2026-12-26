"""Flowsheet calibrate/profile/posterior studies, sigma in the unit of its column. RIGHT: SciPy on the closed form of a tank."""
import warnings,tempfile,shutil,sys,yaml,numpy as np,aquakin
from pathlib import Path
from scipy.optimize import least_squares,brentq
from aquakin.plant import Plant,CSTRUnit
from aquakin.study import run_study,study_charts,check_study
warnings.simplefilter('ignore'); print(aquakin.__file__); R=Path(tempfile.mkdtemp())/'p'; (R/'models').mkdir(parents=True)
(R/'models/m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}},{name: B, units: g_COD/m3, default_concentration: 0.0, composition: {COD: 1.0}}]
conditions: [{name: T, units: K, default: 293.15}]
parameters: {k: {value: 1.5, units: 1/d, transform: positive_log, bounds: [0.001, 50.0]}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 0.6}}]
''')
m=aquakin.load_model_from_file(R/'models/m.yaml'); p=Plant('p'); p.add_unit(CSTRUnit('tank',m,volume=100.,input_port_names=['inlet'],conditions={'T':293.15})); p.add_influent('feed',m.influent({'A':200.},Q=100.,T=288.15),to='tank'); p.to_spec(R/'flowsheet.yaml')
t=np.array([.25,.5,1.,1.5,2.,3.]); rng=np.random.default_rng(4)
def f(k): D=1.; A=200*D/(D+k)*(1-np.exp(-(D+k)*t)); S=.6*200*(1-np.exp(-t))+.4*A; return np.c_[A,S-A]   # A+B/0.6... B=0.6*(A0(1-e^-t)-A)
f=lambda k:np.c_[200/(1+k)*(1-np.exp(-(1+k)*t)),.6*(200*(1-np.exp(-t))-200/(1+k)*(1-np.exp(-(1+k)*t)))]
Y=f(2.)+rng.normal(0,[3.,6.],(6,2)); COD=f(2.).sum(1)+rng.normal(0,5.,6)
ch={'A':lambda y:y[:,0],'B':lambda y:y[:,1],'COD':lambda y:y.sum(1),'tot':lambda y:y.sum(1)}; DAT={'A':Y[:,0],'B':Y[:,1],'COD':COD,'tot':COD}
def right(cs,sig,prof=None):
    g=lambda k:np.concatenate([(ch[c](f(k))-DAT[c])/s for c,s in zip(cs,sig)]); r=least_squares(lambda x:g(np.exp(x[0])),[0.3],xtol=1e-14,ftol=1e-14); k=float(np.exp(r.x[0])); return k,float(k/np.sqrt((r.jac**2).sum()))
F={'g_COD/m3':1,'kg/m3':1e-3,'kg_COD/m3':1e-3,'mg/L':1,None:1,'g/L':1e-3}; n=0
def go(tag,cols,sigma,rs,kind='calibrate',tu=None,**kw):
    """cols: [(channel, header unit)]"""
    global n; n+=1; d=R/f'studies/s{n}'; d.mkdir(parents=True); name={'tot':'tot = [A] + [B]'}
    ex={'T':lambda u:np.full(6,20. if u=='°C' else 293.15)+.1*np.arange(6),'Q':lambda u:np.full(6,100/24 if u=='m3/h' else 100.)}
    hd=['t'+(f' [{tu}]' if tu else '')]+[f'tank.{c}'+(f' [{u}]' if u else '') for c,u in cols]; D=[t*(24 if tu=='h' else 1)]+[ex[c](u) if c in ex else DAT[c]*F[u] for c,u in cols]
    (d/'d.csv').write_text('\n'.join([','.join(hd)]+[','.join(repr(float(x)) for x in r) for r in zip(*D)])+'\n')
    s=dict(kind=kind,observables=[{'stream':'tank','channels':[name.get(c,c) for c,_ in cols]}],free=['m.k'],data='d.csv',use_priors=False,initial_state='default',**kw)
    if sigma is not None: s['sigma']=sigma
    if kind=='calibrate': s['laplace']=True
    (d/'study.yaml').write_text(yaml.safe_dump({'study':s},allow_unicode=True))
    cs=[c for c,_ in cols if c in ch]; r=right(cs,rs) if rs is not None else '?'
    try:
        run_study(d); q=yaml.safe_load((d/'results/fit.yaml').read_text()); got=(q['fitted']['m.k'],q['std']['m.k'])
    except Exception as e: got=type(e).__name__+' '+str(e)[:300]
    bad='' if isinstance(got,tuple) and rs is not None and abs(got[0]/r[0]-1)<3e-3 and abs(got[1]/r[1]-1)<.06 else '<<<'
    print(f'{tag:36} GOT {got} RIGHT {r} {bad}',flush=True); return d
if __name__=='__main__':
    go('no units',[('A',None),('B',None)],[3.,6.],[3.,6.])
    d=go('COD kg/m3',[('COD','kg/m3')],.005,[5.])
    try: print('   chart title', study_charts(d,stream='tank',channels=['COD'])[0]['svg'].split('</text>')[0][-60:])
    except Exception as e: print('   chart',type(e).__name__,str(e)[:150])
    go('A kg_COD/m3, B none',[('A','kg_COD/m3'),('B',None)],[.003,6.],[3.,6.])
    go('A mg/L, one sigma',[('A','mg/L')],3.,[3.])
    go('own channel, no unit',[('tot',None)],5.,[5.])
    go('own channel kg/m3',[('tot','kg/m3')],.005,[5.])
    go('own channel + A none',[('tot','g/L'),('A',None)],[.005,3.],[5.,3.])
    go('T degC and A kg',[('T','°C'),('A','kg/m3')],[.5,.003],[3.])
    go('T K no unit and A',[('T',None),('A',None)],[.5,3.],[3.])
    go('Q m3/h and A',[('Q','m3/h'),('A','kg/m3')],[.1,.003],[3.])
    go('hours',[('A','kg/m3')],.003,[3.],tu='h')
    go('dtmax given',[('A',None)],3.,[3.],integrator={'dtmax':.1})
