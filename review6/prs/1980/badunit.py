import sys,shutil,tempfile,pathlib,warnings; warnings.simplefilter("ignore")
import aquakin; from aquakin.plant import Plant; from aquakin.plant.model_edit import save_model_edits; from aquakin.plant.spec import load_spec_file
for u in ("g","kg_COD/m3"):
  d=pathlib.Path(tempfile.mkdtemp()); f=d/"flowsheet.yaml"; shutil.copy(pathlib.Path(aquakin.__file__).parent/"projects/bsm1/flowsheet.yaml",f)
  try:
    o=save_model_edits(load_spec_file(f),f,model="asm1",name="mine",edits={"parameters":{"muH":{"units":u}}}); p=Plant.from_spec(f); print(u,"saved; muH",float(p.default_parameters()[p.parameter_index("mine.muH")]),"check_units errors",[i.detail[:120] for i in p.check().unit_issues][:2])
  except Exception as e: print(u,type(e).__name__,str(e)[:200])
