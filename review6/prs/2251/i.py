exec(open("2251/a.py").read().split("if __name__")[0]); warnings.simplefilter("ignore")
print(aquakin.__file__)
def live():
  gc.collect(); return {k:sum(type(o).__name__==k for o in gc.get_objects()) for k in ("CompiledPlant","Plant","PlantSolution")}
p=mk()
for i in range(8): setattr(p.units["aer"],"volume",700.+20*i); sv(p); print("edit",i,live(),flush=True)
for i in range(5): sv(mk()); print("fresh",i,live(),flush=True)
del p; print("after del",live())
