"""Regression 3: digesters, asm2d / asm2d_chemp / asm3 plants, BSM1, BSM2."""
from plants import *; from runner import main, obs
S = ('effluent', 'wastage')
SL = {'SI': 28., 'SS': 5., 'XI': 10000., 'XS': 12000., 'XB_H': 10000., 'XB_A': 500., 'XP': 5000., 'SNH': 10., 'SND': 1., 'XND': 500., 'SALK': 6., 'SNO': 1.}
def dig(kind='adm1', Q='170+40*sin(2*pi*t)', **kw):
    from aquakin.plant.bsm import bsm2_warm_start
    m, a = mod('asm1'), mod('adm1'); p = aquakin.Plant('dig', time_unit='d')
    p.add_unit(ADM1DigesterUnit('dig', a, volume=3400.) if kind == 'adm1' else HeadspaceDigesterUnit('dig', a, volume=3400., **kw))
    p.add_unit(aquakin.CSTRUnit('rej', m, 50., ['in'], conditions={'T': 293.15}))
    p.add_influent('sl', InfluentExpression(m, Q=Q, composition=SL), to='dig', translator=ASM1toADM1(m, a)); p.connect('dig', 'rej', translator=ADM1toASM1(a, m)); p.register_stream('effluent', 'rej.out')
    return p
def c01_adm1(r):
    p = dig(Q=170.); 
    from aquakin.plant.bsm import adm1_warm_start  # may not exist
def c02_adm1_dyn(r):
    p = dig(); s = p.solve((0., 20.), jnp.linspace(0, 20, 81)); obs(p, s, r, '', ('dig.effluent', 'rej.out'), age=False); g = p.digester_gas(s); r['gas'] = g; r['names'] = p.state_names()
    try: r['ss'] = p.steady_state(y0=s.state[-1])
    except Exception as e: r['ss'] = str(e)
def c03_a2o(r):
    from aquakin.plant import a2o_influent, a2o_warm_start, build_a2o
    m = mod('asm2d'); p = build_a2o(m, use_takacs=False); p.add_influent('feed', a2o_influent(m)); ss = p.steady_state(y0=a2o_warm_start(p)); r['ss'] = ss; obs(p, p.solve((0., .5), jnp.linspace(0,.5,13), y0=ss.state), r, '', S)
def c04_a2o_fe(r):
    m = mod('asm2d'); p = build_a2o(m, use_takacs=False, ferric=FerricDose(flow=10.)); p.add_influent('feed', a2o_influent(m)); ss = p.steady_state(y0=a2o_warm_start(p)); r['ss'] = ss; obs(p, p.solve((0., .5), jnp.linspace(0,.5,13), y0=ss.state), r, '', S)
def c05_asm3(r):
    m = mod('asm3'); r['sp'] = list(m.species); fe = {k: v for k, v in dict(S_S=60., S_I=30., S_NH=25., X_I=50., X_S=150., X_H=30., S_ALK=6., SS=60., SI=30., SNH=25., XI=50., XS=150., XH=30., SALK=6., SNH4=25., XTSS=200., X_SS=200.).items() if k in m.species}
    p = line(m, m.influent(fe, Q=1000.), clar=IdealClarifier('clar', m, underflow_Q=1030., particulate_species=[s for s in m.species if s[0]=='X']), aer=aquakin.Aeration(kla=240., species=[s for s in m.species if s in ('SO','SO2','S_O','S_O2')][0])); r['fe'] = fe
    obs(p, p.solve((0., 3.), jnp.linspace(0,3,49)), r, '', S)
def c10_asm3_20(r):
    m = mod('asm3'); r['sp'] = list(m.species); fe = {k: v for k, v in dict(S_S=60., S_I=30., S_NH=25., X_I=50., X_S=150., X_H=30., S_ALK=6., SS=60., SI=30., SNH=25., XI=50., XS=150., XH=30., SALK=6., SNH4=25., XTSS=200., X_SS=200.).items() if k in m.species}
    p = line(m, T=293.15, feed=m.influent(fe, Q=1000.), clar=IdealClarifier('clar', m, underflow_Q=1030., particulate_species=[s for s in m.species if s[0]=='X']), aer=aquakin.Aeration(kla=240., species=[s for s in m.species if s in ('SO','SO2','S_O','S_O2')][0])); r['fe'] = fe
    obs(p, p.solve((0., 3.), jnp.linspace(0,3,49)), r, '', S)
def c06_bsm1(r):
    from aquakin.plant.bsm import build_bsm1, load_bsm1_influent, evaluate_bsm1, bsm1_warm_start
    m = mod('asm1'); p = build_bsm1(m); p.add_influent('feed', load_bsm1_influent('dry', m)); s = p.solve((0., 1.), jnp.linspace(0,1,49), y0=bsm1_warm_start(p)); obs(p, s, r, '', ('effluent',)); r['bev'] = evaluate_bsm1(p, s); r['ss'] = p.steady_state()
def c07_bsm1cl(r):
    from aquakin.plant.bsm import build_bsm1_closed_loop, load_bsm1_influent, evaluate_bsm1, bsm1_warm_start
    m = mod('asm1'); p = build_bsm1_closed_loop(m, sensors='benchmark'); p.add_influent('feed', load_bsm1_influent('storm', m), to=p.influent_endpoint); s = p.solve((0., .5), jnp.linspace(0,.5,25), y0=bsm1_warm_start(p)); obs(p, s, r, '', ('effluent',)); r['bev'] = evaluate_bsm1(p, s); r['sig'] = p.signals_at(.5, s.state[-1])
def c08_bsm2(r):
    from aquakin.plant.bsm import bsm2_asm1_model, bsm2_parameters, bsm2_warm_start, build_bsm2, evaluate_bsm2, load_bsm2_influent
    m = bsm2_asm1_model(); a = mod('adm1'); p = build_bsm2(m, a, do_control=True); p.add_influent('feed', load_bsm2_influent('dry', m)); q = bsm2_parameters(m, a); r['q'] = q
    s = p.solve((0., 1.), jnp.linspace(0,1,25), params=q, y0=bsm2_warm_start(p)); r['state'] = s.state; r['bev'] = evaluate_bsm2(p, s, q); r['ev'] = p.evaluate(s, q); r['mb'] = p.mass_balance(s, params=q); r['gas'] = p.digester_gas(s, q); r['age'] = p.sludge_age(s, q); r['eff'] = p.stream(s, 'effluent', q)
def c09_n2o(r):
    m = mod('asm3_2step_n2o_nhx'); r['sp'] = list(m.species); P_=lambda: IdealClarifier('clar', m, underflow_Q=1030., particulate_species=[s for s in m.species if s[0]=='X']); a = aquakin.Aeration(kla=200., species='SO2', stripped={'SN2O': 1.}); p = line(m, cond={'pH': 7.5}, clar=P_(), feed=m.influent({k: v for k, v in dict(SS=60., SI=30., SNH4=30., SNHX=30., SNH=30., XI=50., XS=150., XH=30., SALK=6., SHCO=6.).items() if k in m.species}, Q=1000.), aer=a); s = p.solve((0., 2.), jnp.linspace(0,2,49)); obs(p, s, r, '', S); r['n2o'] = direct_n2o_emission(p, s)
if __name__ == '__main__': main([v for k, v in sorted(globals().items()) if k[0] == 'c' and k[1:3].isdigit() and k != 'c01_adm1'])
