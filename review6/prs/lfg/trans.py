"""1. Patterns of the two shipped interfaces and those BSM2 builds. 2. An own translator that turns an optional pH into a float (the plant never gives it one: it does not declare needs_dest_pH)."""
from plants import *
from aquakin.plant.translators import translator_coupling_pattern
import pickle
P={}
b=b2.build_bsm2()
for c in b.connections:
    if getattr(c,'translator',None) is not None and type(c.translator).__name__!='IdentityTranslator':
        s=time.time(); P[f'{c.from_unit}->{c.to_unit}']=np.asarray(translator_coupling_pattern(c.translator)); print(TREE,type(c.translator).__name__,c.from_unit,c.to_unit,P[f'{c.from_unit}->{c.to_unit}'].sum(),f'{time.time()-s:.1f}s')
pickle.dump(P,open(f'tr_{TREE}.pkl','wb'))
if TREE!='main9' and os.path.exists('tr_main9.pkl'):
    M=pickle.load(open('tr_main9.pkl','rb')); print({k:('equal' if (M[k]==P[k]).all() else (f'only main {int((M[k]&~P[k]).sum())}',f'only PR {int((P[k]&~M[k]).sum())}')) for k in P})
A=aquakin.load_model('asm1'); D=aquakin.load_model('adm1')
class Own:
    source_model=A; target_model=D; k=ASM1toADM1(A,D)
    def __init__(s,mode): s.mode=mode
    def translate(s,C,digester_pH=None):
        if s.mode=='float': pH=7. if digester_pH is None else float(digester_pH)
        elif s.mode=='if': pH=7. if digester_pH is None or digester_pH<5 else digester_pH
        else: pH=7. if digester_pH is None else digester_pH
        return s.k.translate(C,digester_pH=pH)
for md in('plain','float','if'):
    for lab,ic in dict(default=IntegratorConfig(),dense=IntegratorConfig(colored_jacobian=False)).items():
        p=Plant('w',time_unit='d')
        for n in 'ab': p.add_unit(tank(n,A))
        p.add_unit(ADM1DigesterUnit('dig',D,volume=3400.,conditions={'T':308.15})); p.connect('a','b'); p.connect('b','dig',translator=Own(md))
        p.add_influent('feed',A.influent({**F,'SO':0.,'XS':5000.,'XB_H':8000.},Q=170.),to='a.in')
        try: r=f"{float(p.solve((0.,.5),t_eval=jnp.array([0.,.5]),integrator=ic).state[-1].sum()):.6f}"
        except Exception as e: r=type(e).__name__+' '+str(e).split('\n')[0][:160]
        print(TREE,'own translator',md,lab,r,flush=True)
