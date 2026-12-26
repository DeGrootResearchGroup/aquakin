"""Plant.calibrate on one CSTR (chain3 kinetics, constant feed) against a matrix-exponential solution
and a numpy objective: batches, t_span, time_unit, units, NaN, sigma forms, pools, priors, bounds, observables."""
import sys, time
from common import *
import jax.numpy as jnp
from scipy.linalg import expm
from scipy.optimize import minimize
from aquakin import IntegratorConfig
from aquakin.plant import CSTRUnit, Plant, PlantObservable
from aquakin.plant.influent import InfluentSeries
warnings.simplefilter("ignore")
m = load(); IDX = m.species_index; V, Q = 100., 20.; CIN = np.array([8., 1., .5])
pl = Plant("p", time_unit="d")
pl.add_unit(CSTRUnit(name="tank", model=m, volume=V, input_port_names=["inlet"], conditions={"T": 293.15}))
pl.add_influent("feed", InfluentSeries(t=jnp.array([0., 1000.]), Q=jnp.array([Q, Q]), C=jnp.asarray(np.stack([CIN, CIN])), model=m), to="tank.inlet")
print(pl.parameter_names(), pl.initial_state())
def sol(t, p, c0):
    f, k1, k2 = p; D = Q/V
    A = np.array([[-k1, 0, 0], [f*k1, -k2, 0], [(1-f)*k1, k2, 0]]) - D*np.eye(3)
    ss = -np.linalg.solve(A, D*CIN)
    return np.stack([ss + expm(A*x)@(c0-ss) for x in t])
def case(seed):
    g = np.random.default_rng(seed); truth = np.array([.5, .3, .1])*g.uniform(.7, 1.3, 3)
    free = list(map(str, g.permutation(["f", "k1", "k2"])[:g.integers(1, 4)]))
    nb = int(g.integers(1, 3)); tu = g.choice([None, "h"]); tf = 24. if tu else 1.
    ic = nb == 1 and g.random() < .5; ft = ic and g.random() < .5
    chans = list(g.permutation(["A", "B", "Dx = 0.5*[D] + 2*[A]", "D"])[:g.integers(2, 4)]); chans = list(map(str, chans))
    two = g.random() < .5
    W = {"A": [1, 0, 0], "B": [0, 1, 0], "D": [0, 0, 1], "Dx = 0.5*[D] + 2*[A]": [2, 0, .5]}
    ob = [PlantObservable("tank", chans[:1]), PlantObservable("tank.out" if False else "tank", chans[1:])] if two else None
    M = np.array([W[c] for c in chans], float).T
    loss = str(g.choice(["mse", "wmse", "nll", "est"])); T, Y, S, C0, SP = [], [], [], [], []
    for b in range(nb):
        c = g.uniform(1, 10, 3); t0 = float(g.choice([0., 2.])); t = np.sort(g.uniform(t0, 15, int(g.integers(5, 9))))
        y = sol(t-t0, truth, c)@M; s = g.uniform(.1, .5, y.shape); y = y+s*g.normal(size=y.shape)
        y = np.where(g.random(y.shape) < .2, np.nan, y); T.append(t); Y.append(y); S.append(s); C0.append(c); SP.append((t0, 15.) if t0 else None)
    pri = {n: (float(truth["f k1 k2".split().index(n)]), .1) for n in free if g.random() < .4}
    ii = ["f k1 k2".split().index(n) for n in free]
    def unpack(th):
        p = np.array([.5, .3, .1]); p[ii] = np.exp(th[:len(ii)]); cs = [c.copy() for c in C0]
        z = th[len(ii):]
        if ic:
            if ft: e = np.exp(np.r_[0, z]); cs[0][[0, 1]] = cs[0][:2].sum()*e/e.sum()
            else: cs[0][[0, 1]] = np.exp(z)
        return p, cs
    def F(th, pen=True):
        p, cs = unpack(th); r = [sol(t-(sp[0] if sp else 0), p, c)@M-y for t, y, c, sp in zip(T, Y, cs, SP)]
        v = {"mse": lambda: sum(np.nanmean(x**2) for x in r), "wmse": lambda: sum(np.nanmean((x/s)**2) for x, s in zip(r, S)),
             "nll": lambda: sum(np.nansum(np.log(s)+0*x+.5*(x/s)**2) for x, s in zip(r, S)),
             "est": lambda: (lambda R: np.sum(.5*np.sum(~np.isnan(R), 0)*(1+np.log(np.nanmean(R**2, 0)))))(np.concatenate(r))}[loss]()
        return v+sum(.5*((p["f k1 k2".split().index(n)]-a)/s)**2 for n, (a, s) in pri.items())
    f = np.ones(len(chans)); ou = None
    if g.random() < .5:
        ou = {}
        for j, c in enumerate(chans):
            if len(c) == 1: ou[c] = "ug/L" if j % 2 else "kg/m3"; f[j] = 1e3 if j % 2 else 1e-3
    obs = [y*f for y in Y]; sig = {"mse": None, "est": "estimate"}.get(loss, [s*f for s in S])
    spn = [None if s is None else (s[0]*tf, s[1]*tf) for s in SP]
    if nb == 2 and None in spn: spn = [(0., float(t[-1]*tf)) if s is None else s for s, t in zip(spn, T)]
    one = nb == 1; q = lambda x: x[0] if one and isinstance(x, list) else x
    kw = dict(observables=ob) if two else dict(target="tank", observed_channels=chans)
    N = "chain3."
    r = pl.calibrate(q(obs), q([t*tf for t in T]), [N+n for n in free], **kw, observation_units=ou, t_span=q(spn), y0=q([jnp.asarray(c) for c in C0]),
        transforms={N+n: "positive_log" for n in free}, time_unit=tu, loss="nll" if loss == "est" else loss, sigma=q(sig),
        priors=PriorConfig(extra={N+n: v for n, v in pri.items()}) if pri else None, integrator=IntegratorConfig(order=5), 
        free_ic=FreeICConfig(["tank.A", "tank.B"], fixed_total=ft) if ic else None, optimizer=OptimizerConfig(method=str(g.choice(["lbfgsb", "gauss_newton"])), tol=1e-8))
    th = [np.log(r.params_named[N+n]) for n in free]
    if ic: v = np.array(list(r.ic_named[0].values())); th += list(np.log(v[1:]/v[0]) if ft else np.log(v))
    th = np.array(th); o = minimize(F, th, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=1500))
    a = F(th); bad = []
    if abs(r.loss-a) > 1e-2*max(.1, abs(a))*.1: bad.append(f"LOSS got {r.loss} right {a}")
    if a-o.fun > 1e-5*max(1, abs(a)): bad.append(f"OPT {a} best {o.fun} at {np.exp(o.x)} got {np.exp(th)} conv {r.converged}")
    return dict(seed=seed, free=free, nb=nb, tu=tu, ic=ic, ft=ft, ch=chans, two=two, loss=loss, ou=ou, pri=list(pri), rel=abs(r.loss-a)/max(.1, abs(a))), bad
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    t0 = time.time()
    try: d, b = case(s)
    except Exception as e: d, b = s, ["EXC "+type(e).__name__+": "+str(e)[:400]]
    if b: print(d, *b, sep="\n   ")
    print("done", s, bool(b), d if isinstance(d, int) else f"{d['rel']:.1e}", f"{time.time()-t0:.0f}s", flush=True)
