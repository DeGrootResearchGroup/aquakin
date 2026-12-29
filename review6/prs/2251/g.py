exec(open("2251/f.py").read().split('w("plain Plant"')[0])
from aquakin.plant.compiled import CompiledPlant as CP
print("properties shared:",[n for n in vars(CP) if isinstance(vars(CP)[n],property) and hasattr(Plant,n)])
print("shared methods:",[n for n in vars(CP) if callable(getattr(CP,n)) and n[:2]!="__"])
