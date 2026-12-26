"""docs: plant.evaluate(steady) evaluates a steady state. Does it?"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; import traceback
m=mod('asm1'); p=line(m,m.influent(FEED,Q=1000.)); ss=p.steady_state(y0=seedmlss(p,m,SEED))
for f in (lambda: p.evaluate(ss), lambda: p.evaluate(ss, settings=aquakin.EvaluationSettings(indices=True)), lambda: p.mass_balance(ss), lambda: p.sludge_age(ss), lambda: p.evaluate(p.run_to_steady_state(y0=ss.state))):
    try: print(str(f())[:600])
    except Exception: traceback.print_exc(limit=-4)
