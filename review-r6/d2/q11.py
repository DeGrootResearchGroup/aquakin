import aquakin,jax.numpy as jnp,numpy as np,warnings
import aquakin.plant as ap
def T(l,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=type(e).__name__+': '+str(e)[:300]
    print(f'[{l}]',str(r)[:600]); 
    for x in w: print('    W',str(x.message)[:250])
fn=lambda x:jnp.array([x[0]*x[1]])
T('scen no baseline',lambda:aquakin.compare_scenarios(fn,{'a':{'k':2.}},input_names=['k','c']).inputs)
T('scen base',lambda:aquakin.compare_scenarios(fn,{'b':{},'a':{'k':2.}},input_names=['k','c'],baseline=[1.,3.]).outputs)
T('scen typo',lambda:aquakin.compare_scenarios(fn,{'a':{'kk':2.}},input_names=['k','c'],baseline=[1.,3.]).outputs)
r=aquakin.monte_carlo(lambda x:x[0],{'k':{'dist':'lognormal','mean':2.,'std':1.}},n_samples=8192)
o=np.asarray(r.outputs); print('lognormal',o.mean(),o.std())
for k in(dict(quantiles=[5,95]),):
    print([a for a in dir(r) if a[0]!='_'])
C=aquakin.Constraint
f=lambda x:x[0]
T('design min s.t. x>=2',lambda:(lambda r:(r.x,r.fun if hasattr(r,'fun') else None,r))(aquakin.optimize_design(f,[(0.,5.)],constraints=[C(lambda x:x[0]**2,lower=4.)])))
T('infeasible',lambda:aquakin.optimize_design(f,[(0.,1.)],constraints=[C(lambda x:x[0]**2,lower=4.)]))
T('constraint none',lambda:C(f)); 
T('maximize',lambda:aquakin.optimize_design(lambda x:-(x[0]-1)**2+3,[(0.,5.)],maximize=True))
x=aquakin.dgsm(lambda z:jnp.exp(jnp.log(z[0])),[(1.,4.)],inputs=aquakin.InputDistribution('normal',transforms=['positive_log']),n_samples=1024)
print(x); 
m=aquakin.load_model('asm1')
open('t1.csv','w').write('t,Q,SNH\n0,100,20\n1,100,20\n'); open('t2.csv','w').write('t [h],Q [m3/h],SNH [kg_N/m3]\n0,10,0.02\n24,10,0.02\n'); open('t3.csv','w').write('t,Q,T,SNH\n0,100,15,20\n1,100,15,20\n');open('t4.csv','w').write('t,Q,T [degC],SNH\n0,100,15,20\n1,100,15,20\n')
for i in '1234':
    for rd in (ap.read_influent_table,aquakin.read_influent_csv): T(f'table{i} {rd.__name__}',lambda:(lambda s:(s.t,s.Q,s.T,float(s.C[0,m.species_index["SNH"]]),s.units))(rd(f't{i}.csv',m)))
#T('units',lambda:[aquakin.units_match('mg/L','g_COD/m3'),aquakin.units_match('kgCOD/m3','g_COD/m3'),aquakin.conversion_factor('L/s','m3/d'),aquakin.conversion_factor('MGD','m3/d'),aquakin.conversion_factor('gal/d','m3/d'),aquakin.conversion_factor('degC','K'),aquakin.conversion_factor('ML/d','m3/d'),aquakin.conversion_factor('M','mol/L')])
