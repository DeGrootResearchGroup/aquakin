src=open('strict.py').read().split("for s in (False,True):")[0]; exec(src)
import traceback,os
os.environ['EQX_ON_ERROR']='raise'
p=plant(True)
try: p.solve((0.,.2),t_eval=jnp.array([0.,.2]))
except Exception:
    t=[l for l in traceback.format_exc().splitlines() if 'aquakin/' in l and 'File' in l]; print(*t[-16:],sep='\n')
