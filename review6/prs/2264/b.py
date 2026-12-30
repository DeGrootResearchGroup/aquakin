exec(open("2264/a.py").read().split("p,dg=b2()")[0])
# small plants: a user's digester, a heat balance, set_temperature, a study of T; reject alkalinity
def pl(D,T=None,trans=None,**k):
  p=Plant("d",time_unit="d"); p.add_unit(D("dig",ad,volume=3400.,**k)); p.add_influent("f",ad.influent({"X_ch":5.,"S_cat":.02,"S_IN":.05,"S_IC":.05},Q=100.,T=288.15),to="dig"); p.add_unit(MixerUnit("rej",["in"],a1)); p.connect("dig","rej.in",translator=trans or ADM1toASM1(ad,a1)); 
  if T: p.units["dig"].conditions["T"]=T
  return p
al=lambda p,y=None,q=None:float(p.outputs_at(0.,p.initial_state() if y is None else y,p.default_parameters() if q is None else q)[("rej","out")].C[a1.species_index["SALK"]])
class OwnpH(ADM1DigesterUnit):
  def operating_pH(self,state,params): return jnp.asarray(6.5)
class OnlyOp:  # a translator of the user's own, no T_op
  needs_src_pH=True
  def __init__(s): s.t=ADM1toASM1(ad,a1)
  source_model=ad; target_model=a1
  def translate(s,C,digester_pH=None): return s.t.translate(C,digester_pH=digester_pH)
for T in (None,293.15,310.15,328.15):
  r=[]
  for tag,f in (("shipped",lambda:pl(ADM1DigesterUnit,T)),("own operating_pH 6.5",lambda:pl(OwnpH,T)),("own translator",lambda:pl(ADM1DigesterUnit,T,trans=OnlyOp()))):
    try: r.append((tag,round(al(f()),5)))
    except Exception as e: r.append((tag,type(e).__name__+str(e)[:90]))
  print(T,r,flush=True)
p=pl(ADM1DigesterUnit); 
try: p.set_temperature(55.); print("set_temperature 55 C",al(p))
except Exception as e: print("set_temperature",str(e)[:200])
# steady states and a solve at 55 C
for T in (308.15,328.15):
  p=pl(ADM1DigesterUnit,T); s=p.solve((0.,50.),t_eval=np.array([50.])); print("solved",T,float(s.stream("rej.out").C[-1,a1.species_index["SALK"]]),"pH",float(s.stream("dig.effluent").pH[-1]) if hasattr(s.stream("dig.effluent"),"pH") else None)
  z=s.state[-1]; print("     charge the sludge holds, by hand (S_cat - S_an, kmol/m3 x1000) + NH4 ", 1e3*float(z[ad.species_index["S_cat"]]-z[ad.species_index["S_an"]]+z[ad.species_index["S_IN"]]) )
f=jax.vmap(lambda T:p.outputs_at(0.,p.initial_state(),p.default_parameters().at[p.parameter_index("dig.T")].set(T))[("rej","out")].C[a1.species_index["SALK"]])(jnp.array([293.15,308.15,328.15])); print("vmap over dig.T",f)
