"""Finding 6. Two batches, 20 and 3 samples; reference minimizers from a scan on the closed form of (a) sum of means (b) pooled mean."""
from base import *
print(aquakin.__version__)
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); g = np.random.default_rng(3)
t1, t2 = np.linspace(.3, 6, 20), np.array([.5, 1., 2.]); y1, y2 = 20*np.exp(-.6*t1)+1*g.normal(size=20), 20*np.exp(-.6*t2)+1*g.normal(size=3)
K = np.linspace(.4, .9, 50001)[:, None]; s1 = ((20*np.exp(-K*t1)-y1)**2).sum(1); s2 = ((20*np.exp(-K*t2)-y2)**2).sum(1)
print("scan: sum of means", K[np.argmin(s1/20+s2/3), 0], " pooled", K[np.argmin(s1+s2), 0], "std about", 1/np.sqrt((20*t1*np.exp(-.6*t1)).dot(20*t1*np.exp(-.6*t1))+(20*t2*np.exp(-.6*t2)).dot(20*t2*np.exp(-.6*t2))))
C = m.default_concentrations()
for loss, s in (("mse", None), ("wmse", 1.), ("nll", 1.), ("nll", "estimate")):
    f, w = fit(r, [C, C], [y1[:, None], y2[:, None]], [t1, t2], ["k"], observed_species=["A"], loss=loss, sigma=s, laplace=False)
    print(loss, s, f.params_named, "loss", f.loss, "sum of means there", ((20*np.exp(-f.params_named['k']*t1)-y1)**2).mean()+((20*np.exp(-f.params_named['k']*t2)-y2)**2).mean(), w)
