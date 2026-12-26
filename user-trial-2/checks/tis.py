import aquakin, warnings, jax.numpy as jnp
Y="""model: {name: d, version: "1.0", description: d}
species:
  - {name: A, units: mg/L, default_concentration: 0.0}
  - {name: B, units: mg/L, default_concentration: 0.0}
reactions:
  - name: r
    rate: "k * [A]"
    parameters: {k: {value: %r, units: %s}}
    stoichiometry: {A: -1, B: 1}
"""
warnings.simplefilter('always')
for tau_h in (1.,12.,72.,300.):
    for u,f in (('1/s',3600.),('1/h',1.),('1/d',1/24)):
        kh=12.0/tau_h             # k*tau = 12: exact B = 4*12/13
        fn='/opt/trial/hidden/tis_%s.yaml'%u[2]; open(fn,'w').write(Y%(kh/f,u)); m=aquakin.load_model_from_file(fn)
        r=aquakin.TanksInSeries(m,m.default_conditions(),n_tanks=1,residence_time=tau_h*f)
        s=r.steady_state({'A':4.}); A,B=[float(s.C_named(x)[0]) for x in 'AB']
        print(tau_h,'h in',u,'B %.5f exact %.5f err %.2f%%; A %.4f exact %.4f'%(B,48/13,100*(B/(48/13)-1),A,4/13),'A+B %.4f'%(A+B),'conv',s.converged,flush=True)
