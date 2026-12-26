"""Rate p*I*[A]: only the product p*I is seen (p x 10, I / 10 gives the same curve). Neither can have a finite std."""
import sys; sys.path.insert(0, "../coverage")
from models import *
import numpy as np, warnings
from aquakin import *
t = np.linspace(1, 10, 10); y = 10*np.exp(-.1*t)+.2*np.random.default_rng(1).standard_normal(10)
for p0, I0 in ((.1, 1.), (.001, 100.)):
    m = load(DECAY.replace('"k * [A]"', '"p * I * [A]"').replace('{k: {value: 0.3, units: "1/d"}}', f'{{p: {{value: {p0}, units: "1/d"}}, I: {{value: {I0}, units: "1/d"}}}}'))
    r = BatchReactor(m, m.default_conditions())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = calibrate(r, np.array([10., 0]), y, t, ["r1.p", "r1.I"], observed_species=["A"], loss="nll", sigma=.2, optimizer=OptimizerConfig(method="gauss_newton", bounds={"r1.p": (p0*.2, p0*5), "r1.I": (I0*.2, I0*5)}), laplace=LaplaceConfig(method="gauss_newton"))
    print(f.params_named, "std", f.params_named_std, "\n   intervals", f.intervals(), "\n   ", [str(x.message)[:150] for x in w if "null" in str(x.message)], flush=True)
