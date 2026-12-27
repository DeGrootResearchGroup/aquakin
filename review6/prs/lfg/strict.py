"""Shipped option: ASM1toADM1(strict=True). Two ASM1 tanks -> digester, 61 states, default settings, an anoxic feed far inside the interface's regime.
RIGHT: the solve runs and equals strict=False (and the dense solve): the check never trips."""
from plants import *
A=aquakin.load_model('asm1'); D=aquakin.load_model('adm1'); print(aquakin.__file__)
def plant(strict):
    p=Plant('w',time_unit='d')
    for n in 'ab': p.add_unit(tank(n,A))
    p.add_unit(ADM1DigesterUnit('dig',D,volume=3400.,conditions={'T':308.15})); p.connect('a','b'); p.connect('b','dig',translator=ASM1toADM1(A,D,strict=strict))
    p.add_influent('feed',A.influent({**F,'SO':0.,'XS':5000.,'XB_H':8000.},Q=170.),to='a.in'); return p
for s in (False,True):
    for lab,ic in dict(default=IntegratorConfig(),dense=IntegratorConfig(colored_jacobian=False)).items():
        p=plant(s)
        try: r=f"{float(p.solve((0.,.5),t_eval=jnp.array([0.,.5]),integrator=ic).state[-1].sum()):.6f}"
        except Exception as e: r=type(e).__name__+' '+' '.join(l for l in str(e).splitlines() if 'strict=True' in l)[:200]
        print(TREE,f'strict={s}',lab,'n',p.initial_state().size,r,flush=True)
