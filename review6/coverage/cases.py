"""The simulation cases. Each: truth, simulator, reference fit pieces, aquakin call pieces."""
import numpy as np, reference as ref
L = np.log
def tile(v, R): return np.full(R, float(v))

def _decay(n, sig_true, est, K=.3, T=8.):
    t = np.linspace(T/n, T, n)
    return dict(model="DECAY", names=["r1.k"], truth=[K], t=[t], C0=[[10., 0.]], obs=["A"], noise=[sig_true], est=est,
                f=lambda th: ref.decay(np.exp(th[:, 0]), tile(10, len(th)), t))
def _chain(n, noise, est, mask=None):
    t = np.linspace(12/n, 12., n)
    return dict(model="CHAIN", names=["r1.k1", "r2.k2"], truth=[.6, .25], t=[t], C0=[[10., 0., 0.]], obs=["A", "B"], noise=noise, est=est, mask=mask,
                f=lambda th: ref.chain(np.exp(th[:, 0]), np.exp(th[:, 1]), tile(10, len(th)), t))
def _monod(n, noise, est):
    t = np.linspace(4/n, 4., n)
    return dict(model="MONOD", names=["growth.mu", "growth.Ks"], truth=[2., 5.], t=[t], C0=[[20., 1.]], obs=["S", "X"], noise=noise, est=est,
                f=lambda th: ref.monod(np.exp(th[:, 0]), np.exp(th[:, 1]), tile(20, len(th)), tile(1, len(th)), t))
def _batches(est):
    ts = [np.linspace(.5, 8, 5), np.linspace(1, 4, 3), np.linspace(2, 12, 4)]
    A = [10., 4., 20.]
    def f(th): return np.concatenate([ref.decay(np.exp(th[:, 0]), tile(a, len(th)), t) for a, t in zip(A, ts)], 1)
    return dict(model="DECAY", names=["r1.k"], truth=[.3], t=ts, C0=[[a, 0.] for a in A], obs=["A"], noise=[.6], est=est, f=f)
def _pool(n, est, joint):
    t = np.linspace(8/n, 8., n)
    return dict(model="DECAY", names=["r1.k", "ic[0].A"], truth=[.3, 10.], t=[t], C0=[[10., 0.]], obs=["A"], noise=[.7], est=est, free_ic=["A"], joint=joint,
                f=lambda th: ref.decay(np.exp(th[:, 0]), np.exp(th[:, 1]), t))
def _chain_nan(est):
    n = 12; m = np.ones((n, 2), bool); m[1::2, 1] = False; m[0, 0] = False
    return _chain(n, [.4, .15], est, m)
def _prior(est, n):
    c = _decay(n, .8, est); c.update(prior=(.3, .05)); return c

CASES = {
 "decay n=8, sigma given": _decay(8, .5, False),
 "decay n=6, sigma estimated": _decay(6, .5, True),
 "decay n=4, sigma estimated": _decay(4, .3, True),
 "decay n=8, large noise, sigma given": _decay(8, 2., False),
 "chain 2 rates n=10x2, sigma given": _chain(10, [.4, .2], False),
 "chain 2 rates n=6x2, sigma estimated": _chain(6, [.4, .2], True),
 "chain 2 rates n=13x2, sigma estimated": _chain(13, [.4, .2], True),
 "chain, half of B missing, sigma estimated": _chain_nan(True),
 "chain, half of B missing, sigma given": _chain_nan(False),
 "Monod n=10x2, sigma given": _monod(10, [.5, .3], False),
 "Monod n=10x2, sigma estimated": _monod(10, [.5, .3], True),
 "3 batches 5+3+4, sigma given": _batches(False),
 "3 batches 5+3+4, sigma estimated": _batches(True),
 "k and pool n=8, include_ic, sigma given": _pool(8, False, True),
 "k and pool n=8, include_ic, sigma estimated": _pool(8, True, True),
 "k and pool n=8, pools held (default), sigma given": _pool(8, False, False),
 "prior, truth drawn from it, n=5, sigma given": _prior(False, 5),
 "prior, truth drawn from it, n=5, sigma estimated": _prior(True, 5),
}

def simulate(c, R, seed):
    rng = np.random.default_rng(seed)
    truth = np.tile(np.asarray(c["truth"], float), (R, 1))
    if "prior" in c: truth[:, 0] = np.abs(rng.normal(*c["prior"], R))
    y = c["f"](L(truth)); y = y+rng.standard_normal(y.shape)*np.asarray(c["noise"])
    if c.get("mask") is not None: y = np.where(c["mask"], y, np.nan)
    return truth, y
def ref_fit(c, truth, y):
    pr = [(0, *c["prior"])] if "prior" in c else []
    start = np.tile(L(np.asarray(c["truth"], float)), (len(y), 1))
    return ref.Fit(c["f"], y, start, None if c["est"] else np.asarray(c["noise"]), pr)
