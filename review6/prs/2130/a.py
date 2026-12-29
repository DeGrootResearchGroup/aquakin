import warnings,sys,dataclasses,yaml,copy,os,tempfile; warnings.simplefilter("ignore")
import numpy as np,aquakin
from aquakin.plant.interfaces import ASM1toADM1,ADM1toASM1
from aquakin.plant import Plant
from aquakin.plant.spec import check_spec
a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1"); r=np.random.default_rng(0)
for K,s,t in ((ASM1toADM1,a,d),(ADM1toASM1,d,a)):
  Cs=[np.asarray(s.default_concentrations())*10**r.uniform(-2,2,len(s.species)) for _ in range(40)]; pH=[float(r.uniform(5,10)) for _ in Cs]
  run=lambda o:np.stack([np.asarray(o.translate(C,digester_pH=p)) for C,p in zip(Cs,pH)])
  base=run(K(source_model=s,target_model=t)); un=[];us=[];ref=[]
  for f in dataclasses.fields(K):
    if isinstance(f.default,float) or isinstance(f.default,int) and not isinstance(f.default,bool):
      try: o=K(source_model=s,target_model=t,**{f.name:f.default*1.1+(0.1 if f.default==0 else 0)})
      except Exception as e: ref.append(f"{f.name} [{type(e).__name__}] {str(e)[:170]}"); continue
      (us if not np.array_equal(run(o),base) else un).append(f.name)
  print(K.__name__,"\n  counts:",us,"\n  changes nothing, accepted:",un,"\n  refused:"); [print("    ",x) for x in ref]
o=ASM1toADM1(source_model=a,target_model=d)
try: o.pK_a_ac_base=5.; print("set after building: taken")
except Exception as e: print("set after building:",type(e).__name__,str(e)[:100])
for v in (4,"4.76",float("nan"),np.float32(4.76),np.float64(4.76),14):
  try: (ADM1toASM1(source_model=d,target_model=a,pK_w_base=v) if v==14 else ASM1toADM1(source_model=a,target_model=d,pK_a_ac_base=v)); print(repr(v),"ok")
  except Exception as e: print(repr(v),type(e).__name__,str(e)[:180])
R=os.path.dirname(os.path.dirname(aquakin.__file__))
for f in (R+"/aquakin/projects/bsm2/flowsheet.yaml",R+"/tests/fixtures/bsm2_project_0_6_0/flowsheet.yaml",sys.argv[1]):
  c=check_spec(f); print(f[-50:],c["ok"],c.get("error","")[:200])
sp=yaml.safe_load(open(sys.argv[1])); 
def walk(o,k,v):
  if isinstance(o,dict):
    if k in o: o[k]=v; return True
    return any(walk(x,k,v) for x in o.values())
  return isinstance(o,list) and any(walk(x,k,v) for x in o)
b=os.path.dirname(sys.argv[1]); q=copy.deepcopy(sp); print("changed file",walk(q,"pK_a_ac_base",5.)); print(check_spec(q,base_dir=b).get("error"))
p=Plant.from_spec(sys.argv[1]); w=[(c,getattr(c,"translator",None)) for c in p.connections if getattr(c,"translator",None) is not None]; print("translators",[type(x[1]).__name__ for x in w])
for c,tr in w:
  if type(tr).__name__=="ASM1toADM1":
    tr.pK_a_ac_base=5.
    try: p.derivative(p.initial_state()); print("edit in place then use: silent")
    except Exception as e: print("edit in place then use:",type(e).__name__,str(e)[:200])
p2=Plant.from_spec(sys.argv[1]); n=tempfile.mkdtemp(); p2.to_spec(n+"/f.yaml"); print("saved again",check_spec(n+"/f.yaml")["ok"])
