exec(open("2251/a.py").read().split("if __name__")[0]); warnings.simplefilter("ignore")
import os
def rss(): return int(open("/proc/self/statm").read().split()[1])*4096//2**20
def maps(): return sum(1 for _ in open("/proc/self/maps"))
p=mk(); t=time.time()
for i in range(41):
  p.units["aer"].volume=700.+5*i; sv(p)
  if i%10==0: gc.collect(); print("edit",i,"rss MB",rss(),"maps",maps(),"s",round(time.time()-t),flush=True)
if hasattr(p,"_compiled") and "2251" in aquakin.__file__:
  from aquakin.plant.compiled import CompiledPlant as C
  L=[o for o in gc.get_objects() if isinstance(o,C) and o is not p._compiled[1]]
  o=L[3]; seen=set(); fr=[o]
  for d in range(5):
    nx=[]
    for x in fr:
      for r in gc.get_referrers(x):
        if id(r) in seen or r is L or r is fr or r is nx or type(r).__name__=="frame": continue
        seen.add(id(r)); nx.append(r); print("  "*d,type(r).__name__,getattr(r,"__qualname__",""),str(r)[:110].replace("\n"," ") if type(r).__name__ in("function","method","cell","partial") else "")
    fr=nx[:12]
jax.clear_caches(); gc.collect(); print("after clear_caches",rss(),maps())
if "CompiledPlant" in str([type(o) for o in gc.get_objects() if type(o).__name__=="CompiledPlant"][:1]): print(sum(type(o).__name__=="CompiledPlant" for o in gc.get_objects()))
