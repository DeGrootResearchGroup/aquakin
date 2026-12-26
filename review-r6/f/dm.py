import sys,json,warnings,re,pathlib,textwrap,numpy as np; warnings.simplefilter("ignore")
import aquakin,jax.numpy as jnp
out={}; D=pathlib.Path("tmp/blk"); D.mkdir(parents=True,exist_ok=True)
docs=[]
for f in sorted(pathlib.Path("t060").rglob("*")):
    if f.suffix in(".yaml",".yml"):
        t=f.read_text(errors="ignore")
        if "\nspecies:" in t or t.startswith("species:") or "extends:" in t: docs.append((str(f),t))
    elif f.suffix in(".md",".py"):
        t=f.read_text(errors="ignore")
        for i,b in enumerate(re.findall(r'(?:"""|```yaml|\'\'\')\\?\n(.*?)(?:"""|```|\'\'\')',t,re.S)):
            if "model:" in b and ("reactions:" in b or "extends:" in b): docs.append((f"{f}#{i}",textwrap.dedent(b)))
for k,t in docs:
    p=D/"m.yaml"; p.write_text(t)
    src=p if "#" in k else pathlib.Path(k)
    try: m=aquakin.load_model_from_file(src)
    except Exception as e: out[k]="ERR "+type(e).__name__+" "+re.sub(r"\S*m\.yaml","",str(e))[:260]; continue
    try:
        c={}
        for s in m.conditions_required: 
            dc=m.default_conditions(); dc=dc.fields if hasattr(dc,"fields") else dc; c[s]=jnp.atleast_1d(jnp.asarray(dc[s],float))
        C=np.array(m.default_concentrations(),float); C=np.where(C==0,.37,C)
        out[k]=dict(sp=m.species,d=np.asarray(m.dCdt(jnp.asarray(C),m.default_parameters(),c,0)).tolist(),st=np.asarray(m.compute_stoich(m.default_parameters())).tolist())
    except Exception as e: out[k]="EVAL "+repr(e)[:200]
json.dump(out,open(sys.argv[1],"w")); print(len(out))
