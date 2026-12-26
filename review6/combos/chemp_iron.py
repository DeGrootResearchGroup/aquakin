"""A2O on asm2d_chemp with a ferric dose: P and Fe balances and the iron solids in the effluent TSS.
RIGHT: by hand from streams: P content (canonical), Fe = mol of S_Fe3 + FePO4 + Fe(OH)3 states; TSS = the XTSS state against model weights."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from aquakin import canonical_content
m=aquakin.load_model('asm2d_chemp'); fe=[n for n in m.species if 'fe' in n.lower() or 'str' in n.lower()]; print(fe,[m.units_of(n) for n in fe])
p=build_a2o(m,use_takacs=False,ferric=FerricDose(flow=10.)); p.add_influent('feed',a2o_influent(m)); s=p.solve((0.,2.),jnp.linspace(0,2,193),y0=a2o_warm_start(p),balance=True); print(p.mass_balance(s).summary())
x=m.species_index; t=np.asarray(s.t); w=np.asarray(canonical_content(m,'P')); F=np.zeros(len(m.species)); F[[x[n] for n in fe]]=1.
print(p.list_units()); d=[u for u in p.units.values() if isinstance(u,DosingUnit)][0]; dose=np.asarray(d.reagent.composition); vol={n:u.volume for n,u in p.units.items() if isinstance(u,aquakin.CSTRUnit)}
fi=a2o_influent(m); Cin=np.asarray(fi.C)[0]; Q=float(np.asarray(fi.Q)[0]); out=[k for k in p.mass_balance(s).effluent_ports]; print(out)
for nm,v in (('P',w),('Fe mol',F)):
    I=2*(Q*Cin@v+10.*dose@v); O=sum(np.trapezoid(np.asarray(p.stream(s,o).Q)*(np.asarray(p.stream(s,o).C)@v),t) for o in out); A=sum(V*((np.asarray(s.unit_state(n))[-1]-np.asarray(s.unit_state(n))[0])[:len(v)]@v) for n,V in vol.items()); print(nm,'in',I,'out',O,'acc',A,'imbalance',I-O-A)
e=p.stream(s,'effluent'); ev=p.evaluate(s); print('eff',ev.effluent['TSS'],ev.effluent['TP'],ev.sludge); q=np.asarray(e.Q); X=np.asarray(e.C)[:,x['XTSS']]; print('RIGHT TSS state mean',np.trapezoid(q*X,t)/np.trapezoid(q,t),'iron solids g/m3 at end',{n:float(np.asarray(e.C)[-1,x[n]]) for n in fe}, 'wastage XTSS kg/d',np.trapezoid(np.asarray(p.stream(s,'wastage').Q)*np.asarray(p.stream(s,'wastage').C)[:,x['XTSS']],t)/2e3)
