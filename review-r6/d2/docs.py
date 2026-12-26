import sys,inspect,importlib,re
import aquakin
for n in sys.argv[1:]:
    o=aquakin
    parts=n.split('.')
    for i,p in enumerate(parts):
        try: o=getattr(o,p)
        except AttributeError: o=importlib.import_module('aquakin.'+'.'.join(parts[:i+1]))
    print('#####',n)
    try: print(inspect.signature(o))
    except Exception: pass
    print(inspect.getdoc(o))
