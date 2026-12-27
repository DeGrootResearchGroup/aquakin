import warnings; warnings.simplefilter("ignore")
import numpy as np
from tests.unit_cases import *; from tests.unit_cases import CASES
from tests import unit_systems as U
from tests.unit_systems import DAY,HOUR_PLANT,HOUR_CALL,SMALLER,CELSIUS_COD
import tests.unit_cases as uc
for n in ("plant_fit","plant_profile","study_calibrate","study_profile","band_of_a_fit"):
  a=uc.answer(n,DAY)
  for s in (HOUR_PLANT if n!="band_of_a_fit" else HOUR_CALL,CELSIUS_COD):
    b=uc.answer(n,s)
    w={k:float(np.max(np.abs(np.asarray(a[k],float)-np.asarray(b[k],float))/np.maximum(np.abs(np.asarray(a[k],float)),1e-30))) for k in a}
    print(n,s.name,"maxrel",w,flush=True)
  print("   ",{k:(np.asarray(v).round(4).tolist() if np.size(v)<7 else (np.shape(v),bool(np.all(np.isfinite(v))))) for k,v in a.items()},flush=True)
print(uc.SIGMA, uc.START if hasattr(uc,"START") else "")
