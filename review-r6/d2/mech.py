import inspect,re,importlib,dataclasses,pkgutil
import aquakin, aquakin.plant, aquakin.study, aquakin.integrate, aquakin.core
mods=['aquakin','aquakin.plant','aquakin.integrate','aquakin.study','aquakin.core','aquakin.plant.bsm','aquakin.core.charts','aquakin.schema','aquakin.utils','aquakin.core.kernels']
seen={}
def params(doc,sec):
    # parse numpy section
    lines=inspect.cleandoc(doc).split('\n'); out={}; i=0; cur=None; on=False
    while i<len(lines):
        if i+1<len(lines) and re.match(r'^-{3,}\s*$',lines[i+1]) and lines[i].strip():
            on = lines[i].strip() in sec; i+=2; cur=None; continue
        if on and lines[i] and not lines[i][0].isspace():
            m=re.match(r'^([\*\w, ]+?)\s*(?::\s*(.*))?$',lines[i])
            if m:
                cur=[x.strip(' *') for x in m.group(1).split(',')]
                for c in cur: out[c]=[m.group(2) or '','']
        elif on and cur:
            for c in cur: out[c][1]+=' '+lines[i].strip()
        i+=1
    return out
def norm(v): return repr(v)
def check(q,fn,doc,sigsrc):
    if not doc: print('NODOC',q); return
    p=params(doc,('Parameters','Other Parameters'))
    try: sig=inspect.signature(sigsrc)
    except Exception as e: return
    sp={k:v for k,v in sig.parameters.items() if k not in('self','cls')}
    if not p: 
        if len(sp)>2 : print('NOPARAMS',q,list(sp)[:8])
        return
    var=any(v.kind==v.VAR_KEYWORD for v in sp.values())
    for k in p:
        if k not in sp and not var: print('DOC-NOT-SIG',q,k)
    miss=[k for k,v in sp.items() if k not in p and v.kind not in(v.VAR_KEYWORD,v.VAR_POSITIONAL)]
    if miss: print('SIG-NOT-DOC',q,miss)
    for k,(t,b) in p.items():
        if k not in sp: continue
        d=sp[k].default
        txt=t+' || '+b
        for m in re.finditer(r'[Dd]efaults?(?: is| to|:|=| of)? ?\(?(``[^`]+``|`[^`]+`|"[^"]+"|-?[\d.]+(?:e-?\d+)?|None|True|False)',txt):
            s=m.group(1).strip('`"\'. ')
            r=repr(d)
            ok=s in(r,str(d),r.strip("'"))
            try: ok=ok or float(s)==float(d)
            except Exception: pass
            if not ok: print('DEFAULT?',q,k,'stated',s,'real',str(r)[:80],'|',txt[max(0,m.start()-40):m.end()+50].replace('\n',' '))
        if 'optional' in t and d is inspect._empty: print('OPTIONAL-BUT-REQUIRED',q,k)
        if t and not re.search('optional|default',t,re.I) and d is not inspect._empty and not re.search('efault',b): print('  hasdefault-unstated',q,k,str(d)[:40])
def attrs(q,cls):
    p=params(cls.__doc__ or '',('Attributes',))
    f=set(dir(cls))|{x.name for x in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set(dir(cls))
    try: src=inspect.getsource(cls)
    except Exception: src=''
    for k in p:
        if k not in f and f'self.{k}' not in src: print('ATTR?',q,k)
for mn in mods:
    m=importlib.import_module(mn)
    for n in getattr(m,'__all__',[x for x in dir(m) if x[0]!='_']):
        o=getattr(m,n)
        if id(o) in seen or not getattr(o,'__module__','').startswith('aquakin'): continue
        seen[id(o)]=1
        q=mn+'.'+n
        if inspect.isclass(o):
            doc=(o.__doc__ or '')
            if o.__init__ is not object.__init__ and not dataclasses.is_dataclass(o) and o.__init__.__doc__ and 'Parameters' in o.__init__.__doc__: doc+= '\n'+o.__init__.__doc__
            check(q,o,doc,o); attrs(q,o)
            for kn,meth in inspect.getmembers(o):
                if kn[0]=='_' or not (inspect.isfunction(meth) or inspect.ismethod(meth)): continue
                if id(meth) in seen or not meth.__module__.startswith('aquakin'): continue
                seen[id(meth)]=1
                check(q+'.'+kn,meth,meth.__doc__,meth)
        elif callable(o): check(q,o,o.__doc__,o)
print(len(seen))
