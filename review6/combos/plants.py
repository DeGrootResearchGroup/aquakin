"""Plants written as a 0.6.0 user would."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
FEED = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
FEED2 = dict(SF=60., SA=40., SI=30., SNH4=25., SPO4=6., XI=50., XS=150., XH=30., SALK=6., XTSS=200.)
M = {}
def mod(n):
    if n not in M: M[n] = aquakin.load_model(n)
    return M[n]
VAR = dict(Q="1000+300*sin(2*pi*t)", composition={**FEED, "SNH": "30+10*sin(2*pi*t-0.5)"})
def line(m, feed, T=288.15, cond={}, V=(300., 700.), Q=1000., aer=None, clar=None, ferric=None, unit=None, tu='d', dyn=False, name='line', **ck):
    f = {'d': 1., 'h': 1/24.}[tu]
    p = aquakin.Plant(name, time_unit=tu)
    p.add_unit(aquakin.CSTRUnit('anoxic', m, V[0], ['feed', 'ras', 'rec'], conditions={'T': T, **cond}))
    p.add_unit(unit or aquakin.CSTRUnit('aerobic', m, V[1], ['in'], conditions={'T': T, **cond}, aeration=aer or aquakin.Aeration(kla=240.*f)))
    p.add_unit(SetpointSplitter('sp', m, {'rec': 2000.*f}, remainder_port='fwd'))
    p.add_unit(clar or IdealClarifier('clar', m, underflow_Q=1030.*f))
    p.add_unit(SetpointSplitter('ss', m, {'ras': 1000.*f}, remainder_port='was'))
    p.add_influent('feed', feed, to='anoxic.feed')
    p.connect('anoxic', 'aerobic'); p.connect('aerobic', 'sp'); p.connect('sp.rec', 'anoxic.rec'); p.connect('sp.fwd', 'clar')
    p.connect('clar.underflow', 'ss'); p.connect('ss.ras', 'anoxic.ras')
    p.effluent_endpoint = 'clar.overflow'
    for a, b in (('effluent', 'clar.overflow'), ('wastage', 'ss.was'), ('ras', 'ss.ras'), ('internal_recycle', 'sp.rec')): p.register_stream(a, b)
    return p
def seedmlss(p, m, d, units=('anoxic', 'aerobic')):
    return p.initial_state(overrides={u: m.concentrations(d) for u in units})
SEED = {"XB_H": 1500., "XB_A": 100., "XS": 50., "XI": 800., "XP": 400., "SO": 1., "SNO": 5., "SALK": 5.}
SEED2 = dict(XH=1500., XAUT=80., XPAO=200., XPP=50., XPHA=10., XI=800., XS=50., SALK=5., SO2=1., SNO3=5., SNH4=2., SPO4=2., XTSS=3000.)
