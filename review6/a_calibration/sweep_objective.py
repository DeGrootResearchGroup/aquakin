"""Random combinations of loss x transforms x priors x bounds x batches x NaN x sigma forms x
free_ic x observables x units x time unit x optimizer x diff; each against a numpy objective,
a scipy optimum and finite-difference standard errors. usage: sweep_objective.py first last"""
import sys, time, traceback
from common import *
from scipy.optimize import minimize
from aquakin import DifferentiationConfig
warnings.simplefilter("ignore")
m = load(); IDX = m.species_index; PI = m.param_index
R = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT)
TO = {"none": lambda x: x, "positive_log": np.log, "logit": lambda x: np.log(x/(1-x))}
FROM = {"none": lambda x: x, "positive_log": np.exp, "logit": lambda u: 1/(1+np.exp(-u))}

if "--closed" in sys.argv:
    # The solver replaced by the closed form, so thousands of cases test the calibration layer alone.
    import jax.numpy as jnp
    from aquakin.integrate.calibration.problem import _ReactorForwardModel as _RF
    def _closed(self, p, C, tspan, t):
        f, k1, k2 = p[0], p[1], p[2]; d = (k2-k1)*t
        ea, eb = jnp.exp(-k1*t), jnp.exp(-k2*t)
        ds = jnp.where(jnp.abs(d) < 1e-6, 1.0, d)
        phi = jnp.where(jnp.abs(d) < 1e-6, 1-d/2, -jnp.expm1(-ds)/ds)
        A = C[0]*ea; B = C[1]*eb + f*C[0]*k1*t*ea*phi
        return jnp.stack([A, B, C[0]+C[1]+C[2]-A-B], 1)
    _RF.solve_trajectory = _closed

def case(seed):
    g = np.random.default_rng(seed)
    truth = np.array([.5, .3, .1]) * g.uniform(.7, 1.3, 3)
    free = list(map(str, g.permutation(["f", "k1", "k2"]))) 
    free = list(free[:g.integers(1, 4)])
    tr = {n: str(g.choice(["none", "positive_log"] + (["logit"] if n == "f" else []))) for n in free}
    nb = int(g.integers(1, 4))
    loss = str(g.choice(["mse", "wmse", "nll", "nll", "est"]))
    obsmode = str(g.choice(["species", "fn", "tfn", "units"]))
    sp = list(map(str, g.permutation(["A", "B", "D"])))[:g.integers(1, 4)] if obsmode in ("species", "units") else None
    if set(free) - {"k1"} and sp == ["A"]: sp = ["A", "B"]
    tu = g.choice([None, "h", "d"]); tf = 24. if tu == "h" else 1.
    def meas(C, p, tuser):
        if obsmode in ("species", "units"): return C[:, [IDX[s] for s in sp]]
        y = np.stack([C[:, 0] + 2*C[:, 1], C[:, 1]*C[:, 2]*p[0]], 1)
        return y*(1 + 1e-3*tuser[:, None]) if obsmode == "tfn" else y
    import jax.numpy as jnp
    fn = None
    if obsmode == "fn": fn = lambda C, p: jnp.stack([C[0]+2*C[1], C[1]*C[2]*p[0]])
    if obsmode == "tfn": fn = lambda t, C, p: jnp.stack([C[0]+2*C[1], C[1]*C[2]*p[0]])*(1+1e-3*t)
    C0, T, Y, S = [], [], [], []
    ic = None
    if g.random() < .4:
        ic = dict(species=list(map(str, g.permutation(["A", "B"])))[:g.integers(1, 3)])
        if len(ic["species"]) == 2 and g.random() < .5: ic["fixed_total"] = True
        if g.random() < .5: ic["prior_log_std"] = float(g.uniform(.05, .5))
        if not ic.get("fixed_total") and g.random() < .5: ic["bounds"] = {ic["species"][0]: (.5, 9.)}
    sigform = str(g.choice(["scalar", "col", "full", "list"]))
    for b in range(nb):
        c = np.array([g.uniform(5, 15), g.uniform(.5, 5), g.uniform(0, 2)])
        nt = int(g.integers(4, 12)); t = np.sort(g.uniform(0.0, 20, nt)); 
        if g.random() < .3: t[0] = 0.
        y = meas(chain(t, truth, c), truth, t*tf)
        n_out = y.shape[1]
        s = {"scalar": np.full_like(y, .3), "col": np.tile(np.linspace(.1, .5, n_out), (nt, 1))}.get(sigform)
        if s is None: s = g.uniform(.1, .6, y.shape)
        y = y + (s if loss != "est" else .3)*g.standard_normal(y.shape)
        if g.random() < .6:
            mask = g.random(y.shape) < .3
            if b == 1: mask[:, -1] = n_out > 1
            if b == 2: mask[1:] = True
            if not mask.all(): y = np.where(mask, np.nan, y)
        C0.append(c if ic is None or g.random() < .3 else c*np.array([g.uniform(.7, 1.3), g.uniform(.7, 1.3), 1])); T.append(t); Y.append(y); S.append(s)
    nout = Y[0].shape[1]
    if any(np.isnan(np.concatenate(Y)).all(0)): Y[0] = np.nan_to_num(Y[0], nan=1.0)
    pri = {n: (float(truth[PI[n]]*g.uniform(.8, 1.2)), float(truth[PI[n]]*g.uniform(.05, .5))) for n in free if g.random() < .5}
    bnd = {n: (truth[PI[n]]*g.uniform(.3, 1.02), truth[PI[n]]*g.uniform(1.05, 1.9)) for n in free if g.random() < .5}
    bnd = {n: (float(a), float(min(b, .99) if n == "f" else b)) for n, (a, b) in bnd.items()}
    p0 = np.array([.5, .3, .1])
    # ---- independent objective
    m_ic = len(ic["species"]) if ic else 0; ft = bool(ic and ic.get("fixed_total")); mt = m_ic - ft
    icidx = [IDX[s] for s in ic["species"]] if ic else []
    lo = np.array([(ic.get("bounds") or {}).get(s, (1e-3, 1e4)) for s in ic["species"]]) if ic else None
    cen = np.concatenate([np.log(c[icidx][1:]/c[icidx][0]) if ft else np.log(np.clip(c[icidx], lo[:, 0], lo[:, 1])) for c in C0]) if ic else np.zeros(0)
    def unpack(th):
        p = p0.copy()
        for i, n in enumerate(free): p[PI[n]] = FROM[tr[n]](th[i])
        cs = []
        for k, c in enumerate(C0):
            c = c.copy()
            if ic:
                z = th[len(free)+k*mt:len(free)+(k+1)*mt]
                if ft:
                    e = np.exp(np.r_[0, z]); c[icidx] = c[icidx].sum()*e/e.sum()
                else: c[icidx] = np.exp(z)
            cs.append(c)
        return p, cs
    N = sum(np.sum(~np.isnan(y)) for y in Y)
    def resid(th):
        p, cs = unpack(th)
        return [meas(chain(t, p, c), p, t*tf) - y for t, y, c in zip(T, Y, cs)]
    def penalty(th):
        p, _ = unpack(th)
        v = sum(.5*((p[PI[n]]-a)/s)**2 for n, (a, s) in pri.items())
        if ic and ic.get("prior_log_std"): v += .5*np.sum(((th[len(free):]-cen)/ic["prior_log_std"])**2)
        return v
    def data(th):
        r = resid(th)
        if loss == "mse": return sum(np.nanmean(x**2) for x in r)
        if loss == "wmse": return sum(np.nanmean((x/s)**2) for x, s in zip(r, S))
        if loss == "nll": return sum(np.nansum(np.log(s)+.5*(x/s)**2 + 0*x) for x, s in zip(r, S))
        r = np.concatenate(r); n = np.sum(~np.isnan(r), 0); sse = np.nansum(r**2, 0)
        return np.sum(.5*n*np.log(sse/n)) + .5*n.sum()
    def F(th):
        v = data(th) + penalty(th) if np.all(np.isfinite(th)) else 1e30
        return v if np.isfinite(v) else 1e30
    # ---- the fit
    sig = {"scalar": .3, "col": S[0][0], "full": list(S), "list": list(S)}[sigform]
    if loss == "mse": sig = None
    if loss == "est": sig = "estimate"
    obs = Y; ou = None
    if obsmode == "units":
        u = {"A": ("kg/m3", 1e-3), "B": ("mg/L", 1.), "D": ("ug/L", 1e3)}
        ou = {s: u[s][0] for s in sp}; f = np.array([u[s][1] for s in sp])
        obs = [y*f for y in Y]
        if loss not in ("mse", "est"): sig = sig*f if not isinstance(sig, list) else [s*f for s in sig]
    tobs = [t*tf for t in T]
    single = nb == 1
    if single and isinstance(sig, list): sig = sig[0]
    opt = str(g.choice(["lbfgsb", "gauss_newton"])); dm = str(g.choice(["through", "stable", "forward"]))
    if dm == "forward" and opt == "lbfgsb": opt = "gauss_newton"
    diff = {"through": DifferentiationConfig(method="through_solve"), "stable": DifferentiationConfig(method="stable"),
            "forward": DifferentiationConfig(mode="forward", method="through_solve")}[dm]
    lap = str(g.choice(["fd", "gauss_newton"])); incl = bool(g.random() < .7)
    desc = dict(seed=seed, free=free, tr=tr, nb=nb, loss=loss, obs=obsmode, sp=sp, tu=tu, ic=ic, sig=sigform, pri=list(pri), bnd=list(bnd), opt=opt, dm=dm, lap=lap, incl=incl)
    tq = time.time()
    res = aquakin.calibrate(R, C0[0] if single else C0, obs[0] if single else obs, tobs[0] if single else tobs, free,
        transforms=tr, observed_species=sp, observation_fn=fn, observation_units=ou, time_unit=tu, loss="nll" if loss == "est" else loss,
        sigma=sig, priors=PriorConfig(extra=pri) if pri else None, diff=diff,
        optimizer=OptimizerConfig(method=opt, bounds=bnd or None, tol=1e-9),
        laplace=LaplaceConfig(method=lap, include_ic=incl), free_ic=FreeICConfig(**ic) if ic else None)
    desc["tfit"] = round(time.time()-tq); print("fit", desc["tfit"], end=" ")
    th = [TO[tr[n]](res.params_named[n]) for n in free]
    if ic:
        for k in range(nb):
            v = np.array([res.ic_named[k][s] for s in ic["species"]])
            th += list(np.log(v[1:]/v[0]) if ft else np.log(v))
    th = np.array(th, float)
    out = []
    a, b = F(th), res.loss
    if abs(a-b) > 3e-6*max(1e-3, abs(a)): out.append(f"LOSS got {b} right {a}")
    # optimum
    lb = [TO[tr[n]](bnd[n][0]) if n in bnd else -np.inf for n in free]; ub = [TO[tr[n]](bnd[n][1]) if n in bnd else np.inf for n in free]
    if ic: lb += ([-np.inf]*mt if ft else list(np.log(lo[:, 0])))*nb; ub += ([np.inf]*mt if ft else list(np.log(lo[:, 1])))*nb
    lb, ub = np.array(lb), np.array(ub)
    best = None
    for s in (th, np.clip(np.array([TO[tr[n]](truth[PI[n]]) for n in free]+list(cen)), lb, ub)):
        s = np.clip(s, lb+0*lb, ub)
        o = minimize(F, s, method="L-BFGS-B", bounds=list(zip(lb, ub)), options=dict(ftol=1e-15, gtol=1e-9, eps=1e-7))
        o = minimize(F, o.x, method="Nelder-Mead", bounds=list(zip(lb, ub)), options=dict(xatol=1e-9, fatol=1e-14, maxiter=1500, maxfev=1500))
        if best is None or o.fun < best.fun: best = o
    # Hessian by central differences in theta
    n = len(th); h = 1e-4; H = np.zeros((n, n)); E = np.eye(n)*h
    for i in range(n):
        for j in range(n):
            H[i, j] = (F(th+E[i]+E[j])-F(th+E[i]-E[j])-F(th-E[i]+E[j])+F(th-E[i]-E[j]))/4/h/h
    gap = F(th)-best.fun
    if gap > 1e-6*max(1, abs(best.fun)) : out.append(f"OPT loss {F(th)} best {best.fun} th {th} best {best.x} conv {res.converged} {res.message}")
    # criteria
    if loss in ("nll", "est"):
        ll = -data(th) - N/2*np.log(2*np.pi); k = n + (nout if loss == "est" else 0)
        if abs(ll-res.log_likelihood) > 1e-5: out.append(f"LL got {res.log_likelihood} right {ll}")
        if k != res.n_estimated or N != res.n_observations: out.append(f"COUNT {res.n_estimated},{res.n_observations} vs {k},{N}")
        for nm, v in (("aic", 2*k-2*ll), ("bic", k*np.log(N)-2*ll), ("aicc", 2*k-2*ll+2*k*(k+1)/(N-k-1) if N > k+1 else None)):
            if v is None: continue
            q = getattr(aquakin, nm)(res)
            if abs(q-v) > 1e-4: out.append(f"{nm} got {q} right {v}")
    if loss == "est":
        r = np.concatenate(resid(th)); sh = np.sqrt(np.nanmean(r**2, 0))
        if np.max(abs(sh/res.sigma_estimate-1)) > 1e-5: out.append(f"SIG got {res.sigma_estimate} right {sh}")
    # std errors
    if res.params_named_std and loss != "est" :
        act = np.array([(abs(th[i]-lb[i]) < 1e-6) or (abs(th[i]-ub[i]) < 1e-6) for i in range(n)])
        if lap == "gauss_newton":
            w = {"mse": lambda x, s: np.sqrt(2/np.sum(~np.isnan(x)))*x, "wmse": lambda x, s: np.sqrt(2/np.sum(~np.isnan(x)))*x/s, "nll": lambda x, s: x/s}[loss]
            def rv(u):
                p, _ = unpack(u)
                q = [np.nan_to_num(w(x, s)).ravel() for x, s in zip(resid(u), S)]
                q.append(np.array([(p[PI[nn]]-a)/s for nn, (a, s) in pri.items()]))
                if ic and ic.get("prior_log_std"): q.append((u[len(free):]-cen)/ic["prior_log_std"])
                return np.concatenate(q)
            J = np.stack([(rv(th+e)-rv(th-e))/2/h for e in E], 1); H = J.T@J
        keep = ~act
        if ic and not incl: keep[len(free):] = False
        kk = np.flatnonzero(keep)
        if kk.size:
            cov = np.linalg.pinv(H[np.ix_(kk, kk)])
            for i, nn in enumerate(free):
                got = res.params_named_std[nn]
                if act[i]:
                    if not np.isnan(got): out.append(f"STD at bound {nn} {got}")
                    continue
                v = res.params_named[nn]; jac = {"none": 1, "positive_log": v, "logit": v*(1-v)}[tr[nn]]
                right = jac*np.sqrt(cov[list(kk).index(i), list(kk).index(i)])
                if not abs(got/right-1) < 5e-3: out.append(f"STD {nn} got {got} right {right}")
    if "--save" in sys.argv: out += roundtrip(res)
    return desc, out
def cmp(a, b, path):
    if a is None or b is None: return [] if a is None and b is None else [f"{path}: {a} vs {b}"]
    if isinstance(a, dict): return [f"{path} keys {list(a)} {list(b)}"] if list(a) != list(b) else sum((cmp(a[k], b[k], f"{path}.{k}") for k in a), [])
    if isinstance(a, (list, tuple)): return [f"{path} len"] if len(a) != len(b) else sum((cmp(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))), [])
    if isinstance(a, (str, bool)): return [] if a == b else [f"{path}: {a} vs {b}"]
    x, y = np.asarray(a, float), np.asarray(b, float)
    return [] if x.shape == y.shape and np.array_equal(x, y, equal_nan=True) else [f"{path}: {a} vs {b}"]
def roundtrip(res):
    import dataclasses
    d = tempfile.mkdtemp(); res.save(d+"/a"); l = aquakin.load_calibration(d+"/a"); l.save(d+"/b"); l2 = aquakin.load_calibration(d+"/b"); o = []
    for q, w in ((l, "load"), (l2, "reload")):
        for fl in dataclasses.fields(res):
            if fl.name in ("_fit_record", "_model_record", "_noise_information"): continue
            o += cmp(getattr(res, fl.name), getattr(q, fl.name), w+"."+fl.name)
        if res.degrees_of_freedom: o += cmp(res.intervals(), q.intervals(), w+".intervals")
        if res.posterior_cov is not None and np.any(np.diag(np.asarray(res.posterior_cov)) > 0): o += cmp(res.posterior_draws(m, 20), q.posterior_draws(m, 20), w+".draws")
    if res.log_likelihood is not None:
        c = aquakin.compare_models({"a": res, "b": l}); o += cmp(c.values["a"], c.values["b"], "compare")
    return o
if __name__ == "__main__":
    bad = 0
    for s in range(int(sys.argv[1]), int(sys.argv[2])):
        t0 = time.time()
        try: d, o = case(s)
        except Exception as e: d, o = s, ["EXC "+type(e).__name__+": "+str(e)[:300]]
        if o: bad += 1; print(d, *o, sep="\n   ")
        print("done", s, "bad", bad, f"{time.time()-t0:.0f}s", flush=True)
