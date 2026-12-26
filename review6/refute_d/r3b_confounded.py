"""The scored quantity itself confounded with a nuisance: right value is -inf (no information about a alone)."""
import os, sys
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, aquakin
G = np.random.default_rng(5).normal(size=(9, 3)); print(aquakin.__file__)
for q in (1., 3., .1, 7., .3):
    J = np.c_[G[:, 0], q*G[:, 0], G[:, 1]]
    print("n1 =", q, "a: D on ['a'] got", aquakin.design_criterion(J.T@J, "D", subset=["a"], names=["a", "n1", "n2"]), "right -inf")
