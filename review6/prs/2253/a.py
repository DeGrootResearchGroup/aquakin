import warnings,sys; warnings.simplefilter("ignore")
from aquakin.core.declared_composition import content_unit_issue as I
import aquakin,glob,os
U={"iC":"mol/g","iN":"mol_N/g_COD","ik":"kmol/kg","im":"mmol/g","Y":"-","r":"-","M":"g/mol","f":"g/g","nC":"mol_C/mol"}
for c,ok in [("12*iC",1),("12.011 * iC",1),("1.008*iC",1),("1*iC",1),("14*iN",1),("12*ik",1),("12e0*iC",1),("12*iC*Y",1),("12*iC/Y",1),("12*iC*f",1),("M*iC",1),("12000*iC/1000",1),("iC*(24/2)",1),("0.05*12*iC",1),("31*iC/106",1),("0.0094*31*iC",1),("(12+2)*iC",1),("12*iC*(1-f)",1),("12*(iC+iC)",1),("--12*iC",1),
 ("0.012*iC",0),("1.2e-2*iC",0),("12*iC*1e-3",0),("12*iC*10**-3",0),("12*iC*10^-3",0),("12*iC/1000",0),("12*iC/(1000)",0),("12*iC/(Y*1000)",0),("iC/12",0),("12/1000*iC",0),("(12/1000)*iC",0),("12*(1/1000)*iC",0),("12*iC/10/100",0),("12*iC/1000/Y",0),("-0.012*iC",0),("-(12*iC/1000)",0),("12*iC*0",0),("12*(iC/1000)",0),("12*iC/1000 + 0*f",0),("sqrt(144)*iC/1000",0),("0.012*ik",0),("12*im",0),("iC",0),("12*iC/r",0),("12*iC*.001",0),("0.001*(12*iC + 0*iC)",0)]:
  try: i=I(c,"g/m3",U)
  except Exception as e: i=type(e).__name__+": "+str(e)[:80]
  print(f"{'right' if ok else 'wrong':6}{c:26}{'silent' if i is None else 'WARNS'} {'' if i is None else str(i)[:95]}{'   <<<' if (i is None)!=bool(ok) else ''}")
for c in ("12*nC","0.012*nC","0.5*nC*12"): print("species in mol/L:",c,I(c,"mol/L",U))
n=0
for g in glob.glob(os.path.dirname(aquakin.__file__)+"/models/*.yaml")+glob.glob(os.path.dirname(os.path.dirname(aquakin.__file__))+"/examples/**/*.yaml",recursive=True):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: aquakin.load_model_from_file(g); n+=1
    except Exception as e: continue
  if w: print(os.path.basename(g),[str(x.message)[:120] for x in w])
print("loaded",n)
