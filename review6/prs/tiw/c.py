import warnings, os, shutil, tempfile, time, pathlib, aquakin, yaml
from aquakin.plant.spec import plant_from_spec
import aquakin.plant.spec as sp
root=pathlib.Path(aquakin.__file__).parent/"projects"
for d in sorted(root.iterdir()):
  f=d/"flowsheet.yaml"
  if not f.exists(): continue
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    p=aquakin.plant.Plant.from_spec(f)
    c=p.check()
  print(d.name,p.design_flow,[x.category.__name__ for x in w],[z[:300] for z in c.warnings],flush=True)
  try:
    out=pathlib.Path(tempfile.mkdtemp())/"x.yaml"; p.to_spec(out); print("  saved",[l for l in out.read_text().splitlines() if "design_flow" in l])
  except Exception as e: print("  ",type(e).__name__,str(e)[:150])
