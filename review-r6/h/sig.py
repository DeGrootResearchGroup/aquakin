import sys,json,inspect,importlib,pkgutil,dataclasses,re
import aquakin
out={'_file':aquakin.__file__}
seen=set()
mods=['aquakin']+[m.name for m in pkgutil.walk_packages(aquakin.__path__,'aquakin.') if '._' not in m.name and '__main__' not in m.name and 'mcp' not in m.name]
def r(x):
    try: return re.sub(r'0x[0-9a-f]+','',repr(x))[:200]
    except Exception as e: return '?'
def sig(o):
    try: s=inspect.signature(o)
    except Exception: return None
    return [[p.name,str(p.kind)[0:12],('<req>' if p.default is p.empty else r(p.default))] for p in s.parameters.values()]
for m in mods:
    try: M=importlib.import_module(m)
    except Exception as e: out['!'+m]=repr(e)[:100];continue
    names=getattr(M,'__all__',None) or [n for n in vars(M) if not n.startswith('_')]
    for n in names:
        o=getattr(M,n,None)
        if o is None or id(o) in seen and m!='aquakin': continue
        mm=getattr(o,'__module__','') or ''
        if not str(mm).startswith('aquakin'):
            if isinstance(o,(int,float,str,tuple,frozenset)) and n.isupper(): out[f'{m}.{n}']=r(o)
            continue
        if m not in('aquakin','aquakin.plant','aquakin.integrate','aquakin.study') and mm!=m: continue
        out[f'{m}.{n}']=sig(o) if callable(o) else r(o)
        if inspect.isclass(o):
            for k,v in inspect.getmembers(o):
                if k.startswith('_'): continue
                out[f'{m}.{n}.{k}']=sig(v) if callable(v) else 'attr'
json.dump(out,open(sys.argv[1],'w'),indent=0)
