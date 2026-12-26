import warnings,traceback,contextlib,sys,aquakin,numpy as np,jax.numpy as jnp,pathlib
import aquakin.plant as ap
from aquakin.plant import *
OLD=aquakin.__version__=="0.6.0" and "pkg060" in aquakin.__file__
D=pathlib.Path(__file__).parent
print("OLD" if OLD else "NEW",aquakin.__file__)
@contextlib.contextmanager
def item(n):
    print("=====",n)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: yield
        except BaseException as e: print("  RAISED",type(e).__name__,str(e)[:420])
    for x in {(type(q.message).__name__,str(q.message)[:260]) for q in w if q.category is not DeprecationWarning or "aquakin" in str(q.message)}: print("  WARN",*x)
