import warnings,sys,json; warnings.simplefilter("ignore")
import aquakin,itertools; from aquakin.utils.unit_convert import per_cubic_metre,cod_per_unit; import aquakin.models,pathlib
U=set()
for f in pathlib.Path(aquakin.__file__).parent.joinpath("models").glob("*.yaml"):
  try: m=aquakin.load_model(f.stem); U|={m.units_of(s) for s in m.species}
  except Exception: pass
n=["","COD","N","P","SS","TSS","VSS","O2","S","CaCO3","NO3-N","NH4-N","DO","Fe","BOD","HCO3","COD N","N N","SS COD","alkalinity"]
for p,x in itertools.product(("g","mg","kg","ug","10 g","mol","mmol","kmol"),n):
  for pat in ("{p}{x} L^-1","{p}{x} L-1","{p} {x} L-1","{p}_{x} L-1","{p}{x}/L","{p}_{x}/L","{p} {x}/L","L^-1 {p} {x}","{p}{x} m^-3","{p}{x} m-3","{p}{x}/m3","{p}{x}*L^-1","{p}{x} L^-2","{p}{x} L^-1 d^-1","{p}{x}.L-1","{p} L^-1 {x}^2","{p} L^-1 {x}^-1"): U.add(pat.format(p=p,x=x))
U|={"?","-","","1","1/d","g","L","%","pH","g COD^0.5 L-1"}
def t(f,u):
  try: return repr(f(u))
  except Exception as e: return type(e).__name__+str(e)[:60]
json.dump({u:[t(per_cubic_metre,u),t(cod_per_unit,u)] for u in sorted(U)},open("2274/"+sys.argv[1]+".json","w")); print(len(U),t(cod_per_unit,None))
