import warnings,yaml,aquakin,copy
from aquakin.plant import Plant
for f in ("old_template","old_code"):
  s=yaml.safe_load(open(f"1966u/{f}.yaml")); e=next(iter(s["models"].values())); print(f,"model entry",{k:(v if k!="sha256" else "..") for k,v in e.items()})
  for how in ("as saved","set only","both"):
    q=copy.deepcopy(s); e=next(iter(q["models"].values()))
    if how!="as saved": e.pop("parameters",None); e["parameter_set"]="bsm"
    if how=="both":
      for u in q["units"].values():
        if (u.get("conditions") or {}).get("T"): u["conditions"]["T"]=288.15
    yaml.safe_dump(q,open("1966u/x.yaml","w"),sort_keys=False)
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      p=Plant.from_spec("1966u/x.yaml"); r=p.steady_state()
    t=[n for n in p.units if n.endswith("5")][0]; print(" ",how,"SNH %.3f"%float(p.named_state(r.state)[t]["SNH"]),r.converged,[x.category.__name__+": "+str(x.message)[:170] for x in w if x.category.__name__ not in("DeprecationWarning",)],flush=True)
