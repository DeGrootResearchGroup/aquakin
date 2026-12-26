from model import *
import json, time, sys
Y = jnp.array([lab[k].mean() for k in KEYS[:5]]); S = jnp.array([lab[k].std(ddof=1)/4 for k in KEYS[:5]])
def build(x, k_hyd, mode, **tk):
    ch, pr, li, cat, lf = x
    kw = {"K_S_ac": .15*jnp.exp(lf)} if mode == "KS" else {"k_m_ac": 8*jnp.exp(lf)}
    return feed(ch, pr, li, cat/100), par(k_hyd=k_hyd, **kw, **tk)
