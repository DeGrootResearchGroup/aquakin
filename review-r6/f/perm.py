import os,aquakin,pathlib,shutil,warnings; warnings.simplefilter("ignore")
from aquakin.plant import Plant
p=Plant.from_spec("proj/old/plant.yaml"); d=pathlib.Path("permt"); shutil.rmtree(d,ignore_errors=True); shutil.copytree("proj/old/models",d/"models"); f=d/"plant.yaml"
s=p.to_spec(f) if "path" in str(__import__("inspect").signature(p.to_spec)) else None
from aquakin.plant.spec import write_spec,load_spec_file
if not f.exists(): write_spec(load_spec_file("proj/old/plant.yaml"),f,base_dir="proj/old")
print(aquakin.__file__,"plant.yaml",oct(f.stat().st_mode)); os.chmod(f,0o664); write_spec(load_spec_file(f),f); print("group-writable, saved again:",oct(f.stat().st_mode))
