"""Regression 4: gradients, sensitivities, calibration, Fisher, overrides, csv, spec, results and studies."""
from plants import *; from runner import main, obs
import jax, os, pathlib, json
m = mod('asm1'); S = ('effluent', 'wastage')
D = pathlib.Path(os.environ.get('FILES', '/tmp/claude-0/s/258095737608/scratchpad/r6/combos/files6'))
def P(**k): return line(m, InfluentExpression(m, **VAR), **k)
def c01_grad(r):
    p = P(); y = seedmlss(p, m, SEED); q = p.default_parameters(); i = [p.parameter_index(n) for n in ('asm1.muA', 'asm1.KNH_A', 'sp.rec', 'clar.underflow_Q') if n in p.parameter_names()]; r['i'] = i
    f = lambda q: p.stream(p.solve((0., 1.), jnp.linspace(0,1,13), params=q, y0=y), 'effluent', q).C_named('SNH').sum()
    r['f'] = f(q); r['g'] = jax.grad(f)(q)
def c02_sens(r):
    p = P(); y = seedmlss(p, m, SEED); q = p.default_parameters(); s = p.solve_sensitivity(q, ['asm1.muA', 'asm1.KNH_A'], t_span=(0., 1.), t_eval=jnp.linspace(0,1,7), y0=y); r['s'] = s if isinstance(s, tuple) else [s]
    ss = p.steady_state(y0=y); r['sss'] = p.steady_state_sensitivity(state=ss.state, output_fn=lambda y: y[:26], wrt=['asm1.muA', 'asm1.bH' if 'asm1.bH' in p.parameter_names() else 'asm1.muH'])
def c03_cal(r):
    p = P(); y = seedmlss(p, m, SEED); q = p.default_parameters(); t = jnp.linspace(0,2,17); qt = q.at[p.parameter_index('asm1.muA')].set(.6); s = p.solve((0., 2.), t, params=qt, y0=y); o = p.stream(s, 'effluent', qt)
    d = np.stack([o.C_named('SNH'), o.C_named('SNO')], 1)*(1+.03*np.sin(np.arange(34)*7.3).reshape(17, 2))
    from aquakin import PriorConfig
    for k, kw in dict(def_={}, wmse=dict(loss='nll', sigma=np.array([.2, .3])), prior=dict(priors=PriorConfig(use_model=True))).items():
        c = p.calibrate(jnp.asarray(d), t, ['asm1.muA'], observed_channels=['SNH', 'SNO'], y0=y, **kw); r[k] = c
    r['fi'] = plant_fisher_information(p, [PlantObservable('effluent', ['SNH', 'SNO'])], t, ['asm1.muA', 'asm1.KNH_A'], sigma=[.2, .3], y0=y)
def c04_override(r):
    p = P(); y = seedmlss(p, m, SEED); q = p.parameter_values({'sp.rec': 3000., 'asm1.muA': .7}); r['q'] = q; ss = p.steady_state(params=q, y0=y); r['ss'] = ss; s = p.solve((0., 1.), jnp.linspace(0,1,49), params=q, y0=ss.state); r['e'] = p.stream(s, 'effluent', q); r['ev'] = p.evaluate(s, q); r['mb'] = p.mass_balance(s, params=q); r['age'] = p.sludge_age(s, q); r['un'] = p.sludge_age(s); r['d'] = p.derivative(ss.state, q)
def c05_mc(r):
    p = P(); y = seedmlss(p, m, SEED); q = p.default_parameters(); i = p.parameter_index('asm1.muA')
    f = lambda x: p.stream(p.solve((0., .5), params=q.at[i].set(x[0]), y0=y), 'effluent', q.at[i].set(x[0])).C_named('SNH')[-1]
    r['mc'] = aquakin.monte_carlo(f, {'muA': {'dist': 'normal', 'mean': .5, 'std': .05}}, n_samples=4); r['cs'] = aquakin.compare_scenarios(f, {'b': {}, 's': {'muA': .3}}, input_names=['muA'], baseline=[.5])
def c06_write(r):
    """files written by each version into its own folder"""
    me = pathlib.Path(os.getcwd())/'files'; me.mkdir(exist_ok=True)
    p = P(aer=aquakin.Aeration(do_setpoint=2.)); y = seedmlss(p, m, SEED); r['spec'] = p.to_spec(me/'line.yaml'); s = p.solve((0., 1.), jnp.linspace(0,1,25), y0=y); obs(p, s, r, '', S)
    p.stream(s, 'effluent').to_csv(me/'eff.csv'); r['csv'] = open(me/'eff.csv').read()[:1500]; b = read_influent_csv(me/'eff.csv', m); r['back'] = b
if __name__ == '__main__': main([v for k, v in sorted(globals().items()) if k[0] == 'c' and k[1:3].isdigit()])
