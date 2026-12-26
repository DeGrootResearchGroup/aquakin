"""Regression 2: other units and models."""
from plants import *; from runner import main, obs
m = mod('asm1'); S = ('effluent', 'wastage'); C = {'T': 288.15}
V = lambda: InfluentExpression(m, **VAR)
def one(name='p', tu='d'): return aquakin.Plant(name, time_unit=tu)
def c01_storage(r):
    p = one(); p.add_unit(StorageTank('st', m, 500., output_flow=950., initial_fraction=.5)); p.add_unit(aquakin.CSTRUnit('t', m, 400., ['a', 'b'], conditions=C, aeration=aquakin.Aeration(kla=100.)))
    p.add_influent('f', V(), to='st'); p.connect('st.out', 't.a'); p.connect('st.bypass', 't.b'); p.register_stream('effluent', 't.out')
    s = p.solve((0., 2.), jnp.linspace(0,2,97)); obs(p, s, r, '', ('st.out', 'st.bypass', 'effluent')); r['ports'] = p.list_ports('st')
def c02_storage_level(r):
    p = one(); p.add_unit(StorageTank('st', m, 500., level_setpoint=.5, level_gain=5000., output_flow_bias=1000., output_flow_max=2000.)); p.add_influent('f', V(), to='st'); obs(p, p.solve((0., 2.), jnp.linspace(0,2,97)), r, '', ('st.out',))
def c03_delay(r):
    p = one(); p.add_unit(HydraulicDelayUnit('d', m, tau=.05, initial_flow=1000., initial_concentrations=m.concentrations(FEED))); p.add_unit(aquakin.CSTRUnit('t', m, 400., ['a'], conditions=C)); p.add_influent('f', V(), to='d'); p.connect('d', 't'); p.register_stream('effluent', 't.out'); obs(p, p.solve((0., 2.), jnp.linspace(0,2,97)), r, '', ('d.out', 'effluent'))
def c04_primary(r):
    for tm in (0., .1):
        p = one(); p.add_unit(PrimaryClarifier('pc', m, 100., t_m=tm, initial_flow=1000.)); p.add_influent('f', V(), to='pc'); p.register_stream('effluent', 'pc.effluent'); p.register_stream('primary_sludge', 'pc.underflow'); obs(p, p.solve((0., 1.), jnp.linspace(0,1,49)), r, f'{tm}', ('pc.effluent', 'pc.underflow'))
def c05_thick(r):
    p = one(); p.add_unit(IdealThickener('th', m, target_tss_percent=3.)); p.add_influent('f', m.influent({'XB_H': 3000., 'XI': 1000., 'SNH': 5., 'XND': 20.}, Q=100.), to='th'); p.add_unit(aquakin.CSTRUnit('t', m, 50., ['a'], conditions=C)); p.connect('th.underflow', 't'); obs(p, p.solve((0., 1.)), r, '', ('th.overflow', 'th.underflow', 't.out'))
def c06_thresh_ratio(r):
    p = one(); p.add_unit(ThresholdSplitter('th', m, 1100., 'over', 'rest')); p.add_unit(RatioSplitter('rs', m, {'x': .3, 'y': .7})); p.add_unit(MixerUnit('mx', ['a', 'b', 'c'], m)); p.add_unit(aquakin.CSTRUnit('t', m, 400., ['a'], conditions=C)); p.add_influent('f', V(), to='th'); p.connect('th.rest', 'rs'); p.connect('th.over', 'mx.a'); p.connect('rs.x', 'mx.b'); p.connect('rs.y', 'mx.c'); p.connect('mx', 't'); obs(p, p.solve((0., 1.), jnp.linspace(0,1,97)), r, '', ('th.over', 'th.rest', 'rs.x', 'mx.out', 't.out'))
def c07_dose(r):
    for k, d in dict(fix=dict(flow=2.), pi=dict(setpoint=3., measured_species='SNO', sensor='anoxic', gain=1., Kp=-.2, Ti=.1, Tt=.05, flow_offset=1., flow_max=4.)).items():
        p = one(); p.add_unit(DosingUnit('c', Reagent.from_species(m, SS=400000.), **d)); p.add_unit(aquakin.CSTRUnit('anoxic', m, 400., ['a'], conditions=C)); p.add_influent('f', InfluentExpression(m, Q=1000., composition={**FEED, 'SNO': '15+5*sin(2*pi*t)', 'XB_H': 1000.}), to='c'); p.connect('c', 'anoxic'); p.register_stream('effluent', 'anoxic.out'); s = p.solve((0., 1.), jnp.linspace(0,1,49)); obs(p, s, r, k, ('c.out', 'effluent')); r[k+'sig'] = p.signals_at(.5, s.state[24])
def c08_uv(r):
    p = one(); p.add_unit(aquakin.CSTRUnit('t', m, 400., ['a'], conditions=C)); p.add_unit(UVUnit('uv', m, volume=.05, intensity=10., d10=5., max_log=6., inlet_density=1e6, uvt=60., uvt_ref=70.)); p.add_unit(ChlorineContactUnit('cl', m, volume=20., dose=5., ct_per_log=4/1440., decay_rate=20., max_log=4.)); p.add_influent('f', V(), to='t'); p.connect('t', 'uv'); p.connect('uv', 'cl'); obs(p, p.solve((0., 1.), jnp.linspace(0,1,49)), r, '', ('uv.out', 'cl.out'))
PH = lambda k=240.: [SBRPhase('fill', .1, feed=True), SBRPhase('react', .15, kla=k), SBRPhase('settle', .05, settle=True), SBRPhase('decant', .1, decant=True), SBRPhase('idle', .1)]
def c09_sbr(r):
    for fd, kw, inf in (('storage', dict(storage_volume=600., feed_flow=5000.), V()), ('continuous', dict(feed_flow=None), m.influent(FEED, Q=1000.))):
        p = one(); p.add_unit(SBRUnit('sbr', m, PH(), full_volume=1500., decant_flow=5000., settling=InterfaceSettling(400., 200.), particulate_species=['XI','XS','XB_H','XB_A','XP','XND'], initial_fraction=.5, conditions=C, feed=fd, **kw)); p.add_influent('f', inf, to='sbr.feed'); p.register_stream('effluent', 'sbr.effluent')
        s = p.solve((0., 1.5), jnp.linspace(0,1.5,301)); obs(p, s, r, fd, ('sbr.effluent',), age=False)
        if fd == 'storage': r['rep'] = storage_report(p, s, 'sbr')
def c10_sbr_layered(r):
    p = one(); p.add_unit(SBRUnit('sbr', m, PH(), full_volume=1500., decant_flow=5000., feed_flow=None, settling=LayeredSettling(4, 100., 200.), particulate_species=['XI','XS','XB_H','XB_A','XP','XND'], initial_fraction=.5, conditions=C, feed='continuous')); p.add_influent('f', m.influent(FEED, Q=1000.), to='sbr.feed'); obs(p, p.solve((0., 1.), jnp.linspace(0,1,201)), r, '', ('sbr.effluent',), ev=False, age=False)
def c11_mbr(r):
    p = one(); p.add_unit(MBRUnit('mbr', m, 500., aeration=aquakin.Aeration(kla=200.), waste_flow=20., membrane_area=2000., fouling_rate=1e-3, fouling_relax=.1, conditions=C)); p.add_influent('f', V(), to='mbr'); p.register_stream('effluent', 'mbr.permeate'); p.register_stream('wastage', 'mbr.waste'); r['ss'] = p.steady_state(); obs(p, p.solve((0., 1.), jnp.linspace(0,1,49), y0=r['ss'].state), r, '', S)
def c12_ifas(r):
    p = line(m, V(), unit=IFASUnit('aerobic', m, 700., ['in'], specific_surface_area=500., fill_fraction=.4, biofilm_thickness=3e-4, n_layers=4, conditions=C, aeration=aquakin.Aeration(kla=240.))); ss = p.steady_state(); r['ss'] = ss; obs(p, p.solve((0., 1.), jnp.linspace(0,1,49), y0=ss.state), r, '', S)
def c13_ifas_grow(r):
    p = one(); p.add_unit(IFASUnit('t', m, 700., ['in'], specific_surface_area=500., fill_fraction=.4, biofilm_thickness=2e-4, n_layers=4, conditions=C, aeration=aquakin.Aeration(kla=240.), dynamic_thickness=True, biofilm_density=1e4, detachment_rate=200.)); p.add_influent('f', V(), to='t'); p.register_stream('effluent', 't.out'); obs(p, p.solve((0., 3.), jnp.linspace(0,3,49)), r, '', ('effluent',))
def c14_sensor_exp(r):
    p = line(m, V(), aer=aquakin.Aeration(kla_signal='k')); p.add_unit(Sensor('nh', model=m, measured='SNH', signal_name='nhm', tau=.01, order=2, out_min=0., out_max=50., noise=NoiseRecord([0., .3, .6, 1.], [0., .5, -.5, .2]))); p.connect('aerobic', 'nh.measured'); p.add_unit(ExpressionController('ec', signal_name='k', law='clip(100+20*(nhm-2),0,240)')); s = p.solve((0., 1.), jnp.linspace(0,1,49), y0=seedmlss(p, m, SEED)); obs(p, s, r, '', S); r['sig'] = p.signals_at(.5, s.state[24])
def c15_qa_ctrl(r):
    p = line(m, V()); q = aquakin.Plant('q', time_unit='d'); 
    q.add_unit(aquakin.CSTRUnit('anoxic', m, 300., ['feed','ras','rec'], conditions=C)); q.add_unit(aquakin.CSTRUnit('aerobic', m, 700., ['in'], conditions=C, aeration=aquakin.Aeration(kla_signal='kl')))
    q.add_unit(SetpointSplitter('sp', m, {}, remainder_port='fwd', flow_signals={'rec': 'Qa'})); q.add_unit(IdealClarifier('clar', m, underflow_Q=1030.)); q.add_unit(SetpointSplitter('ss', m, {'ras': 1000.}, remainder_port='was'))
    q.add_unit(PIController('pi', m, measured_species='SNO', setpoint=1., Kp=500., Ti=.05, Tt=.03, offset=2000., out_min=0., out_max=5000., signal_name='Qa')); q.add_unit(RecordedSignal('rec', signal_name='kl', record=SignalRecord([0., .5, 1.], [200., 240., 150.])))
    q.add_influent('feed', V(), to='anoxic.feed')
    for a, b in (('anoxic','aerobic'),('aerobic','sp'),('sp.fwd','clar'),('sp.rec','anoxic.rec'),('clar.underflow','ss'),('ss.ras','anoxic.ras'),('anoxic.out','pi.measured')): q.connect(a, b)
    q.register_stream('effluent','clar.overflow'); q.register_stream('wastage','ss.was'); q.register_stream('internal_recycle','sp.rec'); s = q.solve((0., 1.), jnp.linspace(0,1,49), y0=seedmlss(q, m, SEED)); obs(q, s, r, '', S+('sp.rec',))
if __name__ == '__main__': main([v for k, v in sorted(globals().items()) if k[0] == 'c' and k[1:3].isdigit()])
