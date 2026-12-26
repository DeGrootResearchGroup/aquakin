"""F6: a slug (time event) lifts D from 0 to 50 at t=1, past a terminal alarm at 20 (direction=+1). RIGHT if a jump counts: stop at 1."""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve/")
from common import model
m = model(); r = aquakin.BatchReactor(m, m.default_conditions())
E = aquakin.Event
def go(lab, ev):
    try: s = r.solve(jnp.array([10., 0., 0., 0.]), (0., 4.), t_eval=jnp.linspace(0., 4., 5), events=ev); print(lab, s.events_log, "D", np.asarray(s.C[:, 3]))
    except Exception as e: print(lab, type(e).__name__, str(e)[:100])
slug = lambda q: E(at_times=[1.], apply=lambda t, y, a: y.at[3].add(q), name="slug")
al = lambda c, d=1: E(cond_fn=lambda t, y, a: y[3]-c, direction=d, terminal=True, name="alarm")
go("jump over", [slug(50.), al(20.)]); go("jump over, listed first", [al(20.), slug(50.)]); go("jump over, direction 0", [slug(50.), al(20., 0)])
low = E(cond_fn=lambda t, y, a: y[0]-5., direction=-1, apply=lambda t, y, a: y.at[3].add(50.), name="dose when A<5")
go("a state event's dose jumps over", [low, al(20.)])
