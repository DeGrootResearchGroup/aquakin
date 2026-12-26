"""adm1 run in a plain CSTRUnit or an MBRUnit (an anaerobic membrane bioreactor) of 900 m3. RIGHT: COD balance by
hand: feed COD - effluent COD (liquid) - methane reported = 0 at steady state."""
from tiny import *
from aquakin.plant import *
adm1=aquakin.load_model('adm1')
exec(open('digester_ref.py').read().split('R=dict')[0].split('adm1=aqua')[1].split('\n',1)[1])
cod=[s for s in adm1.species if s not in('S_IC','S_IN','S_cat','S_an') and not s.startswith('S_gas')]
for kind in ('digester','cstr','mbr'):
    p=Plant('x',time_unit='d')
    if kind=='digester': p.add_unit(ADM1DigesterUnit('u',adm1,volume=900.,input_port_names=['feed'],conditions={'T':308.15})); outs=['u.effluent']
    if kind=='cstr': p.add_unit(CSTRUnit('u',adm1,volume=900.,input_port_names=['feed'],conditions={'T':308.15})); outs=['u.out']
    if kind=='mbr': p.add_unit(MBRUnit('u',adm1,volume=900.,waste_flow=20.,rejection=.99,particulate_species=[s for s in adm1.species if s.startswith('X_')],conditions={'T':308.15})); outs=['u.permeate','u.waste']
    p.add_influent('feed',adm1.influent(F,Q=45.,T=308.15),to='u.feed')
    print(kind,p.check().summary())
    try:
        s=p.solve((0.,300.),t_eval=jnp.asarray([0.,299.,300.]))
    except Exception as e: print('FAIL',str(e)[:300]); continue
    cin=45*sum(F.get(k,0.) for k in cod); cout=0; gasout=0
    for o in outs:
        z=s.stream(o); cout+=float(z.Q[-1])*sum(float(z.C_named(k)[-1]) for k in cod); gasout+=float(z.Q[-1])*float(z.C_named('S_gas_ch4')[-1])
    g=p.digester_gas(s); st=p.named_state(s.final_state)['u']
    print(kind,'COD in',cin,'liquid out',cout,'S_gas_ch4 in liquid outlets',gasout,'GOT CH4 kg/d',float(g.ch4[-1]),'RIGHT',(cin-cout)/4,'pgas ch4',float(g.p_ch4[-1]))
    mb=p.mass_balance(s,components=('COD',)); print(mb.components['COD'])
