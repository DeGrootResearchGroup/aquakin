"""adm1 in a plain CSTRUnit of 100 m3 (and in an ADM1DigesterUnit of 100 m3), fed the same.
RIGHT: conservation. At steady state the methane leaving = COD in - COD out (g COD) / 64 g COD per mol *16 g/mol (H2 negligible)."""
import aquakin, jax.numpy as jnp, numpy as np, inspect
from aquakin.plant import *
m=aquakin.load_model('adm1')
from aquakin.utils import *
import warnings, sys; VOL=float(sys.argv[1]) if len(sys.argv)>1 else 100.
for kind in ('cstr','digester'):
    p=aquakin.Plant('d',time_unit='d')
    p.add_unit(MixerUnit('fm',['a'],m))
    if kind=='cstr': p.add_unit(aquakin.CSTRUnit('dig',m,volume=VOL,input_port_names=['feed'],conditions={'T':308.15}))
    else: p.add_unit(ADM1DigesterUnit('dig',m,volume=VOL,input_port_names=['feed'],conditions={'T':308.15}))
    p.add_influent('feed',InfluentSeries.constant(m,Q=5.,base='zero',X_ch=20.,X_pr=15.,X_li=10.,X_I=10.,S_cat=0.04,S_IC=0.04,S_IN=0.01),to='fm')
    p.connect('fm','dig.feed'); p.effluent_endpoint='dig.out' if 'dig.out' in [f'dig.{o}' for o in p.units['dig'].output_ports] else None
    sol=p.solve(t_span=(0,410),t_eval=jnp.array([0.,400,410]))
    import dataclasses; sol=dataclasses.replace(sol,t=sol.t[1:],state=sol.state[1:])
    g=p.digester_gas(sol); mb=p.mass_balance(sol)
    eff=p.stream(sol,'dig.'+p.units['dig'].output_ports[0])
    from aquakin import canonical_content
    c=np.asarray(canonical_content(m,'COD',electron_acceptor_cod=False))
    gas=np.array([m.species_phases[s]=='gas' for s in m.species]); cl=np.where(gas,0,c)
    fin=p.stream(sol,'fm.out')
    cin=float(fin.Q[-1])*(np.asarray(fin.C)[-1]@cl); cout=float(eff.Q[-1])*(np.asarray(eff.C)[-1]@cl)
    print(kind,'GOT methane kg/d',float(g.ch4[-1]),'RIGHT (COD in-out)/4',(cin-cout)/4/1000, 'headspace',float(g.p_ch4[-1]))
    print(mb.summary()); print(mb.gas_detail)
    try: print(p.evaluate(sol).digester,p.evaluate(sol).energy)
    except Exception as e: print('ERR',e)
