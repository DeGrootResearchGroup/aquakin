import pathlib,shutil,warnings; warnings.simplefilter("ignore"); import aquakin
from aquakin.study import *
P=pathlib.Path("proj/oth_w").absolute()
try: print(type(list_studies(P)), [(s["name"],s["state"],str(s.get("reasons"))[:110]) for s in list_studies(P)][:4])
except Exception as e: print("list_studies",repr(e)[:200])
