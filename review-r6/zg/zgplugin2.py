"""Pytest plugin and helper: log the loss and gradient of each fit at its start."""
import json, os, traceback
import numpy as np, jax.numpy as jnp
import aquakin.integrate.calibration.driver as D
LOG=os.environ.get("ZG_LOG"); _real=D._check_start_gradient
LAST={}
def wrapped(cfg,bundle,theta0):
    out=_real(cfg,bundle,theta0)
    try:
        v,g=bundle.value_and_grad(jnp.asarray(theta0)); v=float(v); g=np.asarray(g,float); th=np.asarray(theta0,float)
        LAST.update(v=v,g=g.tolist(),theta=th.tolist())
        if LOG:
            with open(LOG,"a") as f: f.write(json.dumps({"test":os.environ.get("PYTEST_CURRENT_TEST",""),"inner":any("profile" in f.filename for f in traceback.extract_stack()),"v":v,"g":g.tolist(),"theta":th.tolist()})+"\n")
    except Exception as e: LAST.update(err=repr(e)[:100])
    return out
D._check_start_gradient=wrapped
