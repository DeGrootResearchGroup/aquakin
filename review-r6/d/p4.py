import re,importlib,aquakin,sys,os
import numpy as np
R='/home/user/aquakin/'
bad=[]
import aquakin.plant, aquakin.study, aquakin.integrate
for pg in sorted(os.listdir(R+'docs'))+['../README.md']:
    if not pg.endswith('.md') or pg in('ci.md','package_structure.md','plant_performance.md','project_reference.md','spec_forward_sensitivity_solver.md'): continue
    t=open(R+'docs/'+pg).read()
    names=set(re.findall(r'\baquakin(?:\.\w+)+',t))
    if pg=='public_api.md':
        names|={'aquakin.'+x for x in re.findall(r'`([A-Za-z_][\w.]*)`',t) if not x.startswith('aquakin')}
    for n in names:
        n=n.rstrip('.'); parts=n.split('.')
        if parts[-1] in('io','md','yaml','mcpb','html','desktop','bat','sh','json','py','git'): continue
        o=aquakin;ok=True
        for i,p in enumerate(parts[1:]):
            if hasattr(o,p): o=getattr(o,p)
            else:
                try: o=importlib.import_module('.'.join(parts[:i+2]))
                except Exception: ok=False;break
        if not ok: bad.append((pg,n))
print('MISSING',bad)
# keyword args in code spans  Name(kw=...)
import inspect
import aquakin.plant as P
from aquakin.plant import bsm
import aquakin.study as S
sp={}
for mod in (aquakin,P,bsm,S):
    for k in dir(mod):
        if not k.startswith('_') and callable(getattr(mod,k)): sp.setdefault(k,getattr(mod,k))
for c in (aquakin.Plant,aquakin.CompiledModel,aquakin.BatchReactor,aquakin.CalibrationResult):
    for k in dir(c):
        if not k.startswith('_') and callable(getattr(c,k)): sp.setdefault(k,getattr(c,k))
for pg in sorted(os.listdir(R+'docs')):
    if not pg.endswith('.md') or pg in('ci.md','package_structure.md','plant_performance.md','project_reference.md','spec_forward_sensitivity_solver.md'): continue
    t=open(R+'docs/'+pg).read()
    t2=re.sub(r'```.*?```','',t,flags=re.S)
    for m in re.finditer(r'`([\w.]+)\(([^`]*)\)`',t2.replace('\n',' ')):
        f=m.group(1).split('.')[-1]
        kws=re.findall(r'(?:^|[,(]\s*)(\w+)=',m.group(2))
        top=[]
        d=0;cur='';args=[]
        for ch in m.group(2):
            if ch in '([{': d+=1
            if ch in ')]}': d-=1
            if ch==',' and d==0: args.append(cur);cur=''
            else: cur+=ch
        args.append(cur)
        kws=[a.split('=')[0].strip() for a in args if re.match(r'^\s*\w+=',a)]
        if f in sp and kws:
            try: sig=inspect.signature(sp[f])
            except Exception: continue
            if any(p.kind==p.VAR_KEYWORD for p in sig.parameters.values()): continue
            for k in kws:
                if k not in sig.parameters: print(pg,'BADKW',f,k,m.group(0)[:100])
# units kinds
import glob
f=glob.glob(R+'aquakin/study/**/bsm1/studies/dry_weather/dry_weather.csv',recursive=True); print(f)
from aquakin.plant import read_influent_table
a=aquakin.load_model('asm1')
t=read_influent_table(f[0],a); b=bsm.load_bsm1_influent('dry',a)
print(t.t.shape,b.t.shape,[float(np.max(np.abs(np.interp(b.t,t.t,np.array(t.C)[:,i])-np.array(b.C)[:,i]))) for i in range(13)], float(np.max(np.abs(np.interp(b.t,t.t,t.Q)-b.Q))))
f=glob.glob(R+'aquakin/study/**/bsm1/studies/steady/study.yaml',recursive=True);print(open(f[0]).read()[:800])
