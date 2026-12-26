"""The problems and an independent reference (scipy ODE, central differences in log parameters): no aquakin here.
Times are in the problem's natural unit; clock > 1 rewrites the model with rates divided and times multiplied by it."""
import itertools
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

# th: free quantities (rate constants with time dimension flagged), rhs(y, th), y0(th), obs, sigma, window, gap, n
P = {
 "a_abc2": dict(names=["r1.k", "r2.k"], th=[.3, .1], per_time=[1, 1], sp=["A", "B"], rhs=lambda y, q: [-q[0]*y[0], q[0]*y[0]-q[1]*y[1]],
    y0=lambda q: [1., 0.], obs=["B"], sig=[.02], win=(.1, 60.), gap=.5, n=2,
    rx=[("r1", "k*[A]", {"k": 0}, {"A": -1, "B": 1}), ("r2", "k*[B]", {"k": 1}, {"B": -1})]),
 "b_decay_ic": dict(names=["r1.k"], th=[.2, 1.], per_time=[1, 0], sp=["A"], ic="A", rhs=lambda y, q: [-q[0]*y[0]],
    y0=lambda q: [q[1]], obs=["A"], sig=[.02], win=(0., 40.), gap=.5, n=3,
    rx=[("r1", "k*[A]", {"k": 0}, {"A": -1})]),
 "c_monod3": dict(names=["g.mu", "g.K"], th=[4., 10.], per_time=[1, 0], sp=["S", "X"],
    rhs=lambda y, q: [-2*q[0]*y[0]/(q[1]+y[0])*y[1], q[0]*y[0]/(q[1]+y[0])*y[1]],
    y0=lambda q: [40., 2.], obs=["S", "X"], sig=[.5, .5], win=(.02, 1.5), gap=.02, n=3,
    rx=[("g", "mu*[S]/(K+[S])*[X]", {"mu": 0, "K": 1}, {"S": -2, "X": 1})]),
 "d_reversible3": dict(names=["f.k", "b.k"], th=[.3, .15], per_time=[1, 1], sp=["A", "B"],
    rhs=lambda y, q: [-q[0]*y[0]+q[1]*y[1], q[0]*y[0]-q[1]*y[1]],
    y0=lambda q: [1., 0.], obs=["A"], sig=[.02], win=(.1, 30.), gap=.5, n=3,
    rx=[("f", "k*[A]", {"k": 0}, {"A": -1, "B": 1}), ("b", "k*[B]", {"k": 1}, {"A": 1, "B": -1})]),
 "f_issue": dict(names=["g.mu", "d.b"], th=[1.164, .4], per_time=[1, 1], sp=["S", "NH", "X"],
    rhs=lambda y, q: [-q[0]*y[0]/(8+y[0])*y[2]/.6, -.08*q[0]*y[0]/(8+y[0])*y[2]+.05*q[1]*y[2], q[0]*y[0]/(8+y[0])*y[2]-q[1]*y[2]],
    y0=lambda q: [30., 5., 12.], obs=["S", "NH"], sig=[.4, .08], win=(.05, 2.), gap=.1, n=2,
    rx=[("g", "mu*[S]/(8.0+[S])*[X]", {"mu": 0}, {"S": '"-1 / 0.6"', "NH": -.08, "X": 1}), ("d", "b*[X]", {"b": 1}, {"X": -1, "NH": .05})]),
}
P["e_abc4"] = dict(P["a_abc2"], n=4, gap=2.)
P["e_abc3"] = dict(P["a_abc2"], n=3, gap=2.)
# the initial concentration known, both parameters, 6 samples (a usual size of design); no grid of all 6: exchange search
P["h_abc6"] = dict(P["a_abc2"], n=6, gap=1.)


class Ref:
    def __init__(self, p, n_t=3001, th=None):
        self.p, q0 = p, np.array(p["th"] if th is None else th, float)
        lo, hi = p["win"]; self.t = np.linspace(lo, hi, n_t); idx = [p["sp"].index(o) for o in p["obs"]]; h = 1e-4
        def sol(q):
            r = solve_ivp(lambda t, y: p["rhs"](y, q), (0, hi), p["y0"](q), method="LSODA", rtol=1e-11, atol=1e-13, t_eval=self.t)
            return r.y[idx]/np.array(p["sig"])[:, None]
        J = []
        for j in range(len(q0)):
            u, d = q0.copy(), q0.copy(); u[j] *= np.exp(h); d[j] *= np.exp(-h); J.append((sol(u)-sol(d))/2/h)
        J = np.array(J); self.Jt = J; self.sp = CubicSpline(self.t, J, axis=2)      # (par, obs, t)
        self.F = np.einsum("iot,jot->ijt", J, J)
    def logdet(self, ts):
        J = self.sp(np.clip(ts, *self.p["win"])); return np.linalg.slogdet(np.einsum("iot,jot->ij", J, J))[1]
    def best(self, m=None):
        """Dense grid of every design, then the 40 best (distinct) refined on the 3001-point table by moving each
        sample and the design as a whole. Returns (value, times, value of the plain grid)."""
        n, t, F, gap = self.p["n"], self.t, self.F, self.p["gap"]
        m = m or {2: 600, 3: 170, 4: 70}.get(n, 0); rng = np.random.default_rng(0)
        if m:
            g = np.linspace(0, len(t)-1, m).round().astype(int)
            C = g[np.array(list(itertools.combinations(range(m), n)))]
        else:
            C = np.sort(np.array([rng.choice(len(t), n, replace=False) for _ in range(300000)]), 1)
        C = C[(np.diff(t[C], axis=1) >= gap-1e-9).all(1)]
        def D(C):
            A = F[:, :, C].sum(-1); return np.log(np.maximum(A[0, 0]*A[1, 1]-A[0, 1]**2, 1e-300))
        v = D(C); vg = v.max(); o = np.argsort(-v); starts = [C[k] for k in o[:20]]+[C[k] for k in rng.choice(o[:max(len(o)//20, 21)], 20)]
        out = []
        for c in starts:
            c = c.copy(); cur = D(c[None])[0]
            while True:
                cand = []
                for i in range(n):
                    X = np.repeat(c[None], len(t), 0); X[:, i] = np.arange(len(t)); cand.append(X)
                    for k in range(i, n):      # shift the block i..k
                        d = np.arange(-60, 61); X = np.repeat(c[None], len(d), 0); X[:, i:k+1] += d[:, None]; cand.append(X)
                X = np.concatenate(cand); X = X[(X >= 0).all(1) & (X < len(t)).all(1)]
                X = X[(np.diff(t[X], axis=1) >= gap-1e-9).all(1)]; w = D(X)
                if w.max() <= cur+1e-12: break
                c, cur = X[w.argmax()], w.max()
            out.append((cur, tuple(t[c].round(3))))
        out.sort(reverse=True); return out[0][0], out[0][1], vg


def starts(p, name, n=60):
    lo, hi = p["win"]
    if name == "a_abc2":                      # the starts of refute_d/r5b_starts.py
        rng = np.random.default_rng(3); L = []
        for _ in range(n):
            s = np.sort(rng.uniform(.5, 59, 2)); s[1] = max(s[1], s[0]+.6); L.append(s)
        return np.array(L)
    rng = np.random.default_rng(11); k, g = p["n"], p["gap"]*1.001
    return np.sort(rng.uniform(lo, hi-(k-1)*g, (n, k)), 1)+g*np.arange(k)


def yaml(p, clock, unit):
    q = [v/clock if f else v for v, f in zip(p["th"], p["per_time"])]; s = 'model: {name: m, version: "1.0", description: d, references: []}\nspecies:\n'
    s += "".join(f"  - {{name: {x}, units: mg/L}}\n" for x in p["sp"])+"conditions: [{name: T, units: K, default: 293.15}]\nreactions:\n"
    for nm, rate, par, st in p["rx"]:
        pp = ", ".join(f"{k}: {{value: {q[i]!r}, units: {'1/'+unit if p['per_time'][i] else 'mg/L'}}}" for k, i in par.items())
        s += f'  - {{name: {nm}, rate: "{rate}", parameters: {{{pp}}}, stoichiometry: {{{", ".join(f"{k}: {v}" for k, v in st.items())}}}}}\n'
    return s
