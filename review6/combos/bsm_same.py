"""BSM1 at explicit parameters (the model's own defaults), so the changed default set drops out. RIGHT: 0.6.0 = checkout."""
from plants import *; from runner import main, obs
def c1_bsm1(r):
    from aquakin.plant.bsm import build_bsm1, load_bsm1_influent, evaluate_bsm1, bsm1_warm_start
    m=mod('asm1'); p=build_bsm1(m); p.add_influent('feed',load_bsm1_influent('dry',m)); q=p.parameter_values({f'asm1.{k}':v for k,v in zip(m.parameters,m.default_parameters())}); r['q']=q
    s=p.solve((0.,1.),jnp.linspace(0,1,49),params=q,y0=bsm1_warm_start(p)); r['st']=s.state; r['bev']=evaluate_bsm1(p,s,q); r['ev']=p.evaluate(s,q); r['mb']=p.mass_balance(s,params=q); r['ss']=p.steady_state(params=q)
def c2_bsm1cl(r):
    from aquakin.plant.bsm import build_bsm1_closed_loop, load_bsm1_influent, evaluate_bsm1, bsm1_warm_start
    m=mod('asm1'); p=build_bsm1_closed_loop(m,sensors='benchmark'); p.add_influent('feed',load_bsm1_influent('storm',m),to=p.influent_endpoint); q=p.parameter_values({f'asm1.{k}':v for k,v in zip(m.parameters,m.default_parameters())}); r['q']=q
    s=p.solve((0.,.5),jnp.linspace(0,.5,25),params=q,y0=bsm1_warm_start(p)); r['st']=s.state; r['bev']=evaluate_bsm1(p,s,q); r['sig']=p.signals_at(.5,s.state[-1],q)
if __name__=='__main__': main([c1_bsm1,c2_bsm1cl])
