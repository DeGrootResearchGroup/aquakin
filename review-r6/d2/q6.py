import aquakin,yaml,warnings,copy,os,numpy as np,jax,jax.numpy as jnp
os.makedirs('mf',exist_ok=True)
base=yaml.safe_load("""
model: {name: m, version: "1.0", description: d, references: []}
species:
  - {name: A, units: g/m3, phase: soluble, default_concentration: 1.0}
  - {name: B, units: g/m3, phase: soluble, default_concentration: 0.5}
conditions:
  - {name: T, units: K, default: 293.15}
  - {name: pH, units: "-", default: 7.0}
parameters: {}
reactions:
  - {name: r, rate: "k*[A]", parameters: {k: {value: 1.0, units: 1/d}}, stoichiometry: {A: -1, B: 1}}
""")
n=0
def L(label,edit,show=None):
    global n;n+=1
    d=copy.deepcopy(base); edit(d); p=f'mf/m{n}.yaml'; yaml.safe_dump(d,open(p,'w'),sort_keys=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=aquakin.load_model_from_file(p); out='OK'
            if show: out+=' '+str(show(m))
        except Exception as e: out=type(e).__name__+': '+str(e)[-420:]; m=None
    print(f'[{label}]',out.replace('\n',' '))
    for x in w: print('     W:',str(x.message)[:420])
    return m
R=lambda m,**c: np.asarray(m.dCdt(m.default_concentrations(),m.default_parameters(),{k:jnp.array([v]) for k,v in {**{f:float(x) for f,x in zip(['T','pH'],[293.15,7.])},**c}.items()},0)).round(5)
def rate(s,p=None):
    def e(d): d['reactions'][0]['rate']=s; d['reactions'][0]['parameters'].update(p or {})
    return e
L('base',lambda d:None,R)
L('pH_inhibit wrong',rate('k*[A]*pH_inhibit(5.5,4.0)'),R)
L('pH_inhibit advised',rate('k*[A]*pH_inhibit(4.0,5.5)'),lambda m:(R(m),R(m,pH=4.)))
# temperature param
def th(d): d['parameters']={'th':{'value':1.07,'units':'-'}}; d['reactions'][0]['parameters']['k']['temperature']={'theta':'tt','T_ref':293.15}
L('theta name undeclared',th)
def th2(d): th(d); d['reactions'][0]['parameters']['k']['temperature']['theta']='th'
L('theta advised',th2,lambda m:(R(m),R(m,T=303.15)))
# auto
def auto(d,cf=None,comp=True,case=False):
    d['reactions'][0]['stoichiometry']={'A':-1,'B':'auto'}
    if comp: d['species'][0]['composition']={'COD':1.0,'N':.1}; d['species'][1]['composition']={'cod' if case else 'COD':2.0}
    if cf: d['reactions'][0]['conserved_for']=cf
L('auto no conserved',lambda d:auto(d)); L('auto advised',lambda d:auto(d,['COD']),R); L('auto two',lambda d:auto(d,['COD','N'])); L('auto case',lambda d:auto(d,['COD'],case=True))
def autop(d,cf): auto(d,cf); d['parameters']={'Y':{'value':.5,'units':'-'}}; d['species'].append({'name':'C','units':'g/m3','composition':{'COD':1.,'N':.05}}); d['reactions'][0]['stoichiometry']['C']='Y'
L('auto param nonsq',lambda d:autop(d,['COD','N']));L('auto param sq',lambda d:autop(d,['COD']),R)
L('comp partial',lambda d:d['species'][0].update(composition={'COD':1.0}))
L('comp partial advised',lambda d:(d['species'][0].update(composition={'COD':1.0}),d['species'][1].update(composition={})),R)
# limiter
def mol(d):
    for s,v in zip(d['species'],(1e-5,1e-5)): s['units']='mol/L'; s['default_concentration']=v
def lim(x):
    def e(d): mol(d); d['positivity_limiter']=x
    return e
show=lambda m:np.asarray(R(m)*1)
S=lambda m: np.asarray(m.dCdt(m.default_concentrations(),m.default_parameters(),{'T':jnp.array([293.15]),'pH':jnp.array([7.])},0))
L('lim default',lim({}),S);L('lim thr',lim({'threshold':1e-9}),S);L('lim excl',lim({'exclude':['A']}),S);L('lim per',lim({'thresholds':{'A':1e-9}}),S)
L('lim on 1e-6 mol of 1e-9?',lim({'thresholds':{'A':1e-9},'exclude':['A']}))
# names
L('species Q',lambda d:d['species'].append({'name':'Q','units':'g/m3'})); L('species Q_',lambda d:d['species'].append({'name':'Q_','units':'g/m3'}))
# prior
L('prior both',lambda d:d['reactions'][0]['parameters']['k'].update(prior={'mean':1.,'std':.1,'range':[.5,2]}))
# composition with param
def cp(u):
    def e(d): d['parameters']={'iN':{'value':86.,'units':u}}; d['species'][0].update(units='gCOD/m3',composition={'COD':1.,'N':'iN'}); d['species'][1].update(composition={'COD':1.})
    return e
import aquakin.core.introspect as I
comp=lambda m:(m.composition if hasattr(m,'composition') else '')
L('comp unit unread',cp('mg'),comp);L('comp unit mgN/gCOD',cp('mgN/gCOD'),lambda m:aquakin.composition_table(m))
def tss(flag):
    def e(d): d['species']+= [{'name':'X1','units':'gTSS/m3','phase':'particulate',**({'lumped_tss':True} if flag else {})},{'name':'X2','units':'gCOD/m3','phase':'particulate'}]
    return e
L('tss',tss(False),lambda m:float(aquakin.derived_TSS(jnp.array([0,0,100.,100.]),m)));L('tss adv',tss(True),lambda m:float(aquakin.derived_TSS(jnp.array([0,0,100.,100.]),m)))
def grp(d): d['reactions'][0]['expressions']={}; 
L('expr sqrt neg',rate('k*sqrt([A]-2)'),R)
