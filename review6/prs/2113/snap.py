import sys,json,warnings,re,glob,hashlib,numpy as np,aquakin,yaml
from pathlib import Path
print(aquakin.__file__)
root=Path(aquakin.__file__).parent.parent; out={}
def rec(key,load):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=load()
        except Exception as e: out[key]={'err':type(e).__name__+str(e).replace(str(root),'')[:500]}; return
        r={'warn':[str(x.message).replace(str(root),'') for x in w],'fp':m._aquakin_source.fingerprint if m._aquakin_source else None}
    p=np.asarray(m.default_parameters()); r['p']=p.tolist()
    import jax.numpy as jnp; C=jnp.asarray(m.default_concentrations())+0.01
    try:
        ca=dict(m.default_conditions().fields)
        r['d']=np.asarray(m.dCdt(C,jnp.asarray(p),ca,0)).tolist()
    except Exception as e: r['d']=type(e).__name__+str(e)[:200]
    for n in ('check_conservation','check_nitrogen'):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                import aquakin.utils.balance as B; f=getattr(B,n)
                v=f(m,m.composition()) if n=='check_conservation' else f(m)
                r[n]=repr(v)[:20000]
            except Exception as e: r[n]=type(e).__name__+str(e)[:300]
    out[key]=r
for f in sorted((root/'aquakin/models').glob('*.yaml')):
    rec('ship/'+f.stem,lambda:aquakin.load_model(f.stem))
    for s in aquakin.parameter_sets(f.stem) if hasattr(aquakin,'parameter_sets') else []:
        n=s if isinstance(s,str) else s.name
        rec(f'ship/{f.stem}+{n}',lambda:aquakin.load_model(f.stem,parameter_set=n))
for m in ('adm1',):
    for a in ('davies','debye_huckel','extended_debye_huckel','none'): rec(f'act/{m}/{a}',lambda:aquakin.load_model(m,activity_model=a))
for base in ('examples','tests/fixtures','aquakin/projects','docs'):
    for f in sorted((root/base).rglob('*.yaml')):
        try: d=yaml.safe_load(f.read_text())
        except Exception: continue
        if isinstance(d,dict) and ('species' in d or 'extends' in d or 'reactions' in d): rec(str(f.relative_to(root)),lambda:aquakin.load_model_from_file(f))
for f in sorted([*(root/'docs').glob('*.md'),root/'README.md']):
    for i,b in enumerate(re.findall(r'```yaml\n(.*?)```',f.read_text(),re.S)):
        try: d=yaml.safe_load(b)
        except Exception: continue
        if isinstance(d,dict) and ('model' in d or 'extends' in d) and ('reactions' in d or 'extends' in d or 'species' in d):
            rec(f'{f.name}#{i}',lambda:aquakin.load_model_from_string(b) if hasattr(aquakin,'load_model_from_string') else (Path('/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2113/_t.yaml').write_text(b),aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2113/_t.yaml'))[1])
json.dump(out,open(sys.argv[1],'w'))
print(len(out),sum('err' in v for v in out.values()))
