"""Candidate: the D objective divided so that SLSQP's first step (minus the gradient) moves no design variable by more
than AQ_STEP of its window; tol stays absolute on log det F. python mkfix.py FILE"""
import sys
f = sys.argv[1]; s = open(f).read()
a = 'v0 = float(value_and_grad(x0)[0])'; b = '    scale = _design_scale(v0, logarithmic=criterion == "D")\n'
assert s.count(a) == s.count(b) == 1
s = s.replace(a, 'v0, g0 = value_and_grad(x0)\n    v0 = float(v0)').replace(b, b+'''    if criterion == "D":
        import os
        scale = max(1.0, float(np.max(np.abs(np.asarray(g0)))) / float(os.environ["AQ_STEP"]))
        tol = tol / scale
''')
open(f, "w").write(s)
