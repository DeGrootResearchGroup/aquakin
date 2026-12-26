"""asm1 line + a side reactor running another model (asm3_2step_anammox on reject water) discharging to a drain: what evaluate says of the main line.
RIGHT: the same main line without the side reactor (identical states), whose figures are checked elsewhere."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
print(aquakin.__file__); m=mod('asm1')
for mn,ox in ((None,None),('asm3_2step_anammox','SO2'),('asm3','SO2'),('asm2d','SO2')):
    p=line(m,InfluentExpression(m,**VAR))
    if mn:
        b=mod(mn); C={'T':303.15}
        if mn=='asm3_2step_anammox': C['pH']=7.5
        try: p.add_unit(aquakin.CSTRUnit('side',b,50.,['in'],conditions=C,aeration=aquakin.Aeration(kla=50.,species=ox)))
        except Exception as e: C.pop('pH',None); p.add_unit(aquakin.CSTRUnit('side',b,50.,['in'],conditions=C,aeration=aquakin.Aeration(kla=50.,species=ox)))
        p.add_influent('reject',b.influent({'SNH4':700.,'SALK':50.},Q=20.),to='side.in')
    y=p.initial_state(overrides={u:m.concentrations(SEED) for u in('anoxic','aerobic')}); s=p.solve((0.,1.),jnp.linspace(0,1,49),y0=y)
    for f in (lambda:p.evaluate(s).sludge,lambda:p.evaluate(s).effluent['TN']['mean'],lambda:p.sludge_age(s,influent_name='feed').SRT,lambda:p.evaluate(s,settings=aquakin.EvaluationSettings(roles={'effluent':'clar.overflow','wastage':'ss.was'})).notes):
        try: print(mn,f())
        except Exception as e: print(mn,'EXC',type(e).__name__,str(e)[:300])
