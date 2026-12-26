import aquakin
m=aquakin.load_model_from_file("my_water.yaml")
print(m.parameters); print(m.check_units()); print(m.reactions if hasattr(m,'reactions') else '')
raw=aquakin.load_model("ozone_bromate")
A=140/50000
C=dict(O3=1.6/48000,C_T=A); C["Br-"]=110e-6/79.904
for mod in (raw,m):
  tr=aquakin.TanksInSeries(mod,mod.default_conditions().with_(pH=7.9,OH_scavenging=4.75e4),n_tanks=5,residence_time=840.)
  s=tr.steady_state(C)
  print(type(s), s.C.shape)
  p=s.profile_named("O3"); print("O3 mg/L",p*48000)
  print("Rct",s.profile_named("OH")/p); print("BrO3 ug/L",s.C_named("BrO3-",units="ug/L") if 0 else s.C_named("BrO3-")*127.9e6)
try: s.C_named("BrO3-",units="ug/L")
except Exception as e: print(type(e),e)
