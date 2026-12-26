"""use_priors= in each function that names it, then the advice."""
import aquakin,inspect,re
print(aquakin.__file__)
import aquakin.integrate as I
from aquakin.plant import Plant
seen=0
import pkgutil,importlib
done=set()
def tryit(n,f):
    global seen
    if id(f) in done: return
    done.add(id(f))
    try: f(use_priors=True)
    except TypeError as e:
        if 'priors=' in str(e): seen+=1; print(n,'|',str(e))
    except Exception as e: pass
for n in dir(aquakin):
    o=getattr(aquakin,n)
    if inspect.isfunction(o): tryit(n,o)
for n in dir(Plant):
    o=getattr(Plant,n)
    if inspect.isfunction(o): tryit('Plant.'+n,o)
print(seen); print([ (n) for n in dir(aquakin) if callable(getattr(aquakin,n)) and inspect.isfunction(getattr(aquakin,n)) and 'priors' in inspect.signature(getattr(aquakin,n)).parameters],[n for n in dir(Plant) if inspect.isfunction(getattr(Plant,n)) and 'priors' in inspect.signature(getattr(Plant,n)).parameters])
print(aquakin.PriorConfig(), aquakin.PriorConfig(extra={'k':(1.,.2)},use_model=False))
