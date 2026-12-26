import aquakin,numpy as np,jax.numpy as jnp
open('work/%s.yaml'%('o' if 'pkg060' in aquakin.__file__ else 'n'),'w').write('''model: {name: disinf, version: "1", description: d}
species: [{name: S, units: g/m3, default_concentration: 1.0, phase: soluble}, {name: X, units: g/m3, default_concentration: 1.0, phase: particulate}]
conditions: [{name: pH, units: "-", default: 7.0}]
parameters: {k: {value: %s, units: 1/%s}}
reactions: [{name: r, rate: "k*[S]", stoichiometry: {S: -1}}]
''')
import inspect
for u,f in(('d',1.),('h',24.)):
    s='''model: {name: disinf, version: "1", description: d}
species: [{name: S, units: g/m3, default_concentration: 1.0, phase: soluble}, {name: X, units: g/m3, default_concentration: 1.0, phase: particulate}]
conditions: [{name: pH, units: "-", default: 7.0}]
parameters: {k: {value: %r, units: 1/%s}}
reactions: [{name: r, rate: "k*[S]", stoichiometry: {S: -1}}]
'''%(480./f,u)
    fn='work/b%s%s.yaml'%(u,'o' if 'pkg060' in aquakin.__file__ else 'n');open(fn,'w').write(s);m=aquakin.load_model_from_file(fn)
    for D,l in((1e-4,'D per day as documented'),(1e-4/f,'D converted to model time')):
        r=aquakin.BiofilmReactor(m,m.default_conditions(),n_layers=20,thickness=1e-3,area_per_volume=100.,diffusivity=D,boundary_layer=1e-4)
        q=r.solve(jnp.array([1.,1.]),t_span=(0.,.2*f),t_eval=jnp.array([.2*f]));y=np.asarray(q.C_named('S')) if hasattr(q,'C_named') else None
        print(u,l,float(np.ravel(y)[-1]) if y is not None else dir(q))
