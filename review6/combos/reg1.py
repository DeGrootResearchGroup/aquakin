"""Regression 1: asm1 lines: steady, dynamic, evaluate, balance, controllers, hourly clock, heat balance."""
from plants import *; from runner import main, obs
m = mod('asm1'); TE = jnp.linspace(0., 2., 97)
S = ('effluent', 'wastage')
def c01_const(r):
    p = line(m, m.influent(FEED, Q=1000.)); y = seedmlss(p, m, SEED); ss = p.steady_state(y0=y); r['ss'] = ss
    obs(p, p.solve((0., 2.), TE, y0=ss.state), r, '', S); r['names'] = p.state_names(); r['pn'] = p.parameter_names(); r['pv'] = p.default_parameters()
def c02_var(r):
    p = line(m, InfluentExpression(m, **VAR, T="288+3*sin(2*pi*t/5)")); obs(p, p.solve((0., 3.), jnp.linspace(0, 3, 145), y0=seedmlss(p, m, SEED)), r, '', S, window=(1., 3.), limits=(aquakin.Limit('effluent','TN',15.,basis='mean',period=1.), aquakin.Limit('effluent','SNH',4.,basis='percentile',q=95)))
def c03_do(r):
    p = line(m, InfluentExpression(m, **VAR), aer=aquakin.Aeration(do_setpoint=2.)); ss = p.steady_state(y0=seedmlss(p, m, SEED)); r['ss'] = ss
    s = p.solve((0., 2.), TE, y0=ss.state); obs(p, s, r, '', S); r['sig'] = p.signals_at(1.3, s.state[60])
def c04_do_alpha(r):
    p = line(m, InfluentExpression(m, **VAR, T=285.15), aer=aquakin.Aeration(do_setpoint=1.5, alpha=0.6, beta=.95, temperature_correction=True)); s = p.solve((0., 1.), jnp.linspace(0,1,49), y0=seedmlss(p, m, SEED)); obs(p, s, r, '', S, aeration_system=aquakin.plant.AerationSystem(depth=4.5))
def c05_hour(r):
    d = dict(VAR); d['Q'] = "(1000+300*sin(2*pi*t/24))/24"; d['composition'] = {**FEED, "SNH": "30+10*sin(2*pi*t/24-0.5)"}
    p = line(m, InfluentExpression(m, **d), tu='h'); s = p.solve((0., 48.), TE*24, y0=seedmlss(p, m, SEED)); obs(p, s, r, '', S)
def c06_hour_do_takacs(r):
    d = dict(VAR); d['Q'] = "(1000+300*sin(2*pi*t/24))/24"; d['composition'] = {**FEED, "SNH": "30+10*sin(2*pi*t/24-0.5)"}
    p = line(m, InfluentExpression(m, **d), tu='h', aer=aquakin.Aeration(do_setpoint=2., Kp=25/24., Ti=.002*24, Tt=.001*24, kla_offset=5., kla_max=15.), clar=TakacsClarifier('clar', m, area=80., height=4., underflow_Q=1030./24))
    s = p.solve((0., 24.), jnp.linspace(0, 24, 49), y0=seedmlss(p, m, SEED)); obs(p, s, r, '', S)
def c07_takacs(r):
    p = line(m, InfluentExpression(m, **VAR), clar=TakacsClarifier('clar', m, area=80., height=4., underflow_Q=1030.)); ss = p.steady_state(y0=seedmlss(p, m, SEED)); r['ss'] = ss; obs(p, p.solve((0., 1.), jnp.linspace(0,1,49), y0=ss.state), r, '', S)
def c08_heat(r):
    p = line(m, InfluentExpression(m, **VAR, T="288+3*sin(2*pi*t)")); p.set_temperature_model(HeatBalanceTemperature()); s = p.solve((0., 1.), jnp.linspace(0,1,49)); obs(p, s, r, '', S)
def c09_cold(r):
    p = line(m, m.influent(FEED, Q=1000.)).set_temperature(10.); r['ss'] = p.steady_state(y0=seedmlss(p, m, SEED)); r['f'] = p.run_to_steady_state(y0=r['ss'].state)
def c10_group(r):
    p = aquakin.Plant('g', time_unit='d')
    p.add_unit(ActivatedSludgeTank('ast', m, [TankZone('a', 200.), TankZone('b', 400., aerated=True, kla=200.), TankZone('c', 200., aerated=True, do_setpoint=1.)], ['feed', 'ras'], conditions={'T': 288.15}, internal_recycle=2000., internal_recycle_to='a'))
    p.add_unit(IdealClarifier('clar', m, underflow_Q=1030.)); p.add_unit(SetpointSplitter('ss', m, {'ras': 1000.}, remainder_port='was'))
    p.add_influent('feed', InfluentExpression(m, **VAR), to='ast.feed'); p.connect('ast', 'clar'); p.connect('clar.underflow', 'ss'); p.connect('ss.ras', 'ast.ras'); p.register_stream('effluent', 'clar.overflow'); p.register_stream('wastage', 'ss.was')
    obs(p, p.solve((0., 1.), jnp.linspace(0,1,49)), r, '', S)
def c11_expr_flows(r):
    p = line(m, InfluentExpression(m, **VAR), clar=IdealClarifier('clar', m, underflow_Q='1030+200*step(t-0.5)')); obs(p, p.solve((0., 1.), jnp.linspace(0,1,49), y0=seedmlss(p, m, SEED)), r, '', S)
def c12_event(r):
    p = line(m, m.influent(FEED, Q=1000.)); fl = [(u, e) for u, es in p.state_names().items() for e in es]; i = fl.index(('anoxic', 'SS')); j = fl.index(('aerobic', 'SNH'))
    ev = [aquakin.Event(at_times=[.5, 1.], apply=lambda t, y, q: y.at[i].add(50.), name='slug'), aquakin.Event(cond_fn=lambda t, y, q: y[j]-3., apply=lambda t, y, q: y.at[j].add(5.), name='nh', direction=-1)]
    s = p.solve((0., 1.5), jnp.linspace(0,1.5,61), y0=seedmlss(p, m, SEED), events=ev); r['log'] = [list(x) for x in s.events_log]; obs(p, s, r, '', S)
def c13_forward_fast(r):
    p = line(m, InfluentExpression(m, **VAR)); obs(p, p.solve((0., 2.), TE, y0=seedmlss(p, m, SEED), forward_fast=True), r, '', S)
if __name__ == '__main__': main([v for k, v in sorted(globals().items()) if k[0] == 'c' and k[1:3].isdigit()])
