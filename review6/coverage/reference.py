"""Independent numpy implementation of the fits and of the documented intervals,
vectorized over replicates: closed-form or RK4 model solutions, Levenberg-
Marquardt on the concentrated likelihood, finite-difference Hessian, the noise
correction as documented, and the profile-likelihood interval. Uses nothing from aquakin."""
import numpy as np
from scipy.stats import t as tdist, norm

# --- models: f(q [R,p] physical, batches) -> [R, nrow, nout]
def decay(k, A0, t):
    return (A0[:, None] * np.exp(-k[:, None] * t))[..., None]

def chain(k1, k2, A0, t):
    a = A0[:, None] * np.exp(-k1[:, None] * t)
    d = (k2 - k1)[:, None]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    b = A0[:, None] * k1[:, None] / d * (np.exp(-k1[:, None] * t) - np.exp(-k2[:, None] * t))
    return np.stack([a, b], -1)

def monod(mu, Ks, S0, X0, t, nsub=12):
    S, X = S0.copy(), X0.copy()
    out, t0 = [], 0.0
    def rhs(S, X):
        S = np.maximum(S, 0)
        g = mu * S / (Ks + S) * X
        return -2 * g, g
    for tk in t:
        h = (tk - t0) / nsub
        for _ in range(nsub):
            a = rhs(S, X); b = rhs(S + h/2*a[0], X + h/2*a[1])
            c = rhs(S + h/2*b[0], X + h/2*b[1]); d = rhs(S + h*c[0], X + h*c[1])
            S = S + h/6*(a[0]+2*b[0]+2*c[0]+d[0]); X = X + h/6*(a[1]+2*b[1]+2*c[1]+d[1])
        out.append(np.stack([S, X], -1)); t0 = tk
    return np.stack(out, 1)


class Fit:
    """All-replicate fit. f(theta [R,p]) -> [R,N,m]; y the same shape, NaN = missing.
    sigma: array (m,) or None (estimated). prior: list of (i, mean, std) on physical exp(theta_i)."""
    def __init__(s, f, y, theta0, sigma=None, prior=(), log=None):
        s.f, s.y, s.sig, s.prior = f, y, sigma, prior
        s.R, s.N, s.m = y.shape
        s.p = theta0.shape[1]
        s.ok = np.isfinite(y)
        s.n = s.ok.sum(1).astype(float)              # [R,m]
        s.log = np.ones(s.p, bool) if log is None else np.asarray(log)
        s.theta = s.solve(theta0.copy())
    def phys(s, th): return np.where(s.log, np.exp(np.where(s.log, th, 0)), th)
    def res(s, th): return np.where(s.ok, s.f(th) - np.nan_to_num(s.y), 0.0)
    def sse(s, th): return (s.res(th)**2).sum(1)
    def pen(s, th):
        q = s.phys(th); return sum((0.5*((q[:, i]-m)/sd)**2 for i, m, sd in s.prior), np.zeros(len(th)))
    def obj(s, th):
        S = s.sse(th)
        if s.sig is None: v = (s.n/2*np.log(S/s.n)).sum(1)
        else: v = (S/(2*s.sig**2)).sum(1)
        v = v + s.pen(th)
        return np.where(np.isfinite(v), v, 1e300)
    def jac(s, th, h=1e-5):
        J = []
        for i in range(s.p):
            e = np.zeros(s.p); e[i] = h
            J.append((s.res(th+e)-s.res(th-e))/(2*h))
        return np.stack(J, -1)                       # [R,N,m,p]
    def noise(s, th): return np.sqrt(s.sse(th)/s.n) if s.sig is None else np.broadcast_to(s.sig, (s.R, s.m))
    def solve(s, th, free=None, iters=60):
        free = np.ones(s.p, bool) if free is None else free
        lam = np.full(s.R, 1e-3); val = s.obj(th)
        for _ in range(iters):
            r, J, sg = s.res(th), s.jac(th), s.noise(th)
            g = np.einsum("rnmp,rnm,rm->rp", J, r, 1/sg**2)
            H = np.einsum("rnmp,rnmq,rm->rpq", J, J, 1/sg**2)
            q = s.phys(th)
            for i, m, sd in s.prior:
                d = q[:, i] if s.log[i] else 1.0
                g[:, i] += (q[:, i]-m)/sd**2*d; H[:, i, i] += (d/sd)**2
            g, H = g[:, free], H[:, free][:, :, free]
            D = np.einsum("rii->ri", H)
            A = H + (lam[:, None]*D)[..., None]*np.eye(free.sum()) + 1e-14*np.eye(free.sum())
            step = np.zeros_like(th); step[:, free] = -np.linalg.solve(A, g[..., None])[..., 0]
            step = np.clip(step, -1, 1); new = th+step; nv = s.obj(new)
            good = nv <= val
            th = np.where(good[:, None], new, th); val = np.where(good, nv, val)
            lam = np.where(good, lam/5, lam*8).clip(1e-12, 1e8)
            if np.max(np.abs(step[good]), initial=0) < 1e-10 and _ > 5: break
        return th
    def grad(s, th):
        g = np.einsum("rnmp,rnm,rm->rp", s.jac(th), s.res(th), 1/s.noise(th)**2); q = s.phys(th)
        for i, m, sd in s.prior: g[:, i] += (q[:, i]-m)/sd**2*(q[:, i] if s.log[i] else 1.0)
        return g
    def hess(s, th, h=1e-3):
        H = np.stack([(s.grad(th+h*e)-s.grad(th-h*e))/(2*h) for e in np.eye(s.p)], -1)
        return (H+H.transpose(0, 2, 1))/2
    def laplace(s, method="fd", correct=True, reported=None):
        """(std, dof) in theta. reported: number of leading coordinates in H (pools held)."""
        th = s.theta; k = s.p if reported is None else reported
        J, sg = s.jac(th), s.noise(th)
        F = np.einsum("rnmp,rnmq,rm->rmpq", J, J, 1/sg**2)
        P = np.zeros((s.R, s.p, s.p)); q = s.phys(th)
        for i, m, sd in s.prior: P[:, i, i] += ((q[:, i] if s.log[i] else 1.0)/sd)**2
        full = F.sum(1)+P
        H = (s.hess(th) if method == "fd" else full)[:, :k, :k]
        inf = np.full((s.R, k), np.inf)
        if s.sig is not None or not correct:
            return np.sqrt(np.einsum("rii->ri", np.linalg.inv(H))), inf
        if s.m == 1 and not len(s.prior):
            nu = s.n[:, 0]-s.p
            C = np.linalg.inv(H*(nu/s.n[:, 0])[:, None, None])
            return np.sqrt(np.einsum("rii->ri", C)), np.repeat(nu[:, None], k, 1)
        pj = np.einsum("rpq,rmqp->rm", np.linalg.inv(full), F)
        nu = s.n-pj; Fk = (F*(nu/s.n)[..., None, None])[:, :, :k, :k]
        C = np.linalg.inv(Fk.sum(1)+P[:, :k, :k]); var = np.einsum("rii->ri", C)
        vj = np.einsum("rpi,rmpq,rqi->rmi", C, Fk, C)
        dof = var**2/((vj**2/nu[..., None]).sum(1))
        if method == "fd":
            before = np.einsum("rii->ri", np.linalg.inv(full[:, :k, :k]))
            sh = np.sqrt(before/var); H = H*sh[:, :, None]*sh[:, None, :]
            var = np.einsum("rii->ri", np.linalg.inv(H))
        return np.sqrt(var), dof
    def interval(s, std, dof, level=.95):
        z = np.where(np.isinf(dof), norm.ppf(.5+level/2), tdist.ppf(.5+level/2, np.where(np.isinf(dof), 1, dof)))
        k = std.shape[1]; return s.theta[:, :k]-z*std, s.theta[:, :k]+z*std
    def profile_covers(s, i, truth, dof, ratio):
        """Does the profile interval contain the truth? (rise at truth below the threshold)"""
        free = np.ones(s.p, bool); free[i] = False
        th = s.theta.copy(); 
        # walk to the truth in steps so the nuisance follows
        for a in np.linspace(0, 1, 6)[1:]:
            th[:, i] = s.theta[:, i]+a*(truth-s.theta[:, i])
            th = s.solve(th, free, 25) if free.any() else th
        rise = s.obj(th)-s.obj(s.theta)
        t = tdist.ppf(.975, np.where(np.isinf(dof), 1, dof))
        thr = np.where(np.isinf(dof), 1.92, .5*dof*ratio*np.log1p(t**2/np.where(np.isinf(dof), 1, dof)))
        return rise <= thr
