import warnings; warnings.simplefilter("ignore"); import yaml,aquakin; from aquakin.study import *; from pathlib import Path
w=Path("one_new").absolute(); print(aquakin.__file__.split("/")[-3],{x["name"]:(x["state"],x.get("reasons")) for x in list_studies(w)}); f=w/"studies"
print("evaluate the saved run made by base:",run_study(f/"ev",replace=True).state,yaml.safe_load((f/"ev/results/evaluation.yaml").read_text())["digester"])
