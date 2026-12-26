"""#1921 item 1: a reset that jumps the state past another event's threshold.

A tank gets a slug of D at t=1 (time event) that takes D from 0 to 50. A state event stops the run
(terminal) when D rises through 20, and a third counts it. D then washes out as 50 exp(-(Q/V)(t-1)),
so D is above 20 from t=1 to 1 + (V/Q) ln(2.5).
RIGHT (if 'crosses' includes a jump): the alarm fires at t=1. GOT: the log."""
from common import *
from aquakin import Event
m = model()
p = Plant("p", time_unit="d"); p.add_unit(cstr("t", m, 100.)); p.add_influent("f", aquakin.plant.influent.InfluentSeries.constant(m, {"A": 10.}, Q=100.), to="t.in")
D = lambda t, y, a: y[3] - 20.
for direction in (1, 0, -1):
    s = p.solve((0., 4.), t_eval=jnp.linspace(0., 4., 9), events=[Event(at_times=[1.], apply=lambda t, y, a: y.at[3].add(50.), name="slug"), Event(cond_fn=D, direction=direction, terminal=(direction == 1), name="alarm")])
    print(direction, "GOT log", s.events_log, "D", np.round(np.asarray(s.state[:, 3]), 2))
