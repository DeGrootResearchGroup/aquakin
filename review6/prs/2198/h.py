exec(open("2198/a.py").read().split('if __name__')[0])
from aquakin.plant.units import ReactionBalanceUnit
import aquakin.plant as ap, inspect
from aquakin.plant import mbr,sbr,headspace,ifas,digester,takacs,storage,primary_clarifier,delay,disinfection
print({c.__name__:isinstance(c.__new__(c),ReactionBalanceUnit) for mod in (mbr,sbr,headspace,ifas,digester,takacs,storage,primary_clarifier,delay,disinfection) for n,c in inspect.getmembers(mod,inspect.isclass) if c.__module__==mod.__name__ and hasattr(c,"rhs")},flush=True)
import aquakin.plant.washed_out as wo, aquakin.plant.steady_solve as ss
runs=[0]; old=ss._forward_fallback
def cnt(*a,**k): runs[0]+=1; r=old(*a,**k); print("      forward run: time",r.time,"conv",r.converged,flush=True); return r
ss._forward_fallback=cnt
sh=[("t","XB_H"),("t","XB_A")]
# washed-out states as the next start (a sweep)
p=cstr("d") if callable(cstr) else None
r=go("tank, own start",p,None,sh); y=r.state
for i in range(3): 
  r=go(f"  next start = last answer ({i+1})",p,y,sh); y=r.state
e=p.solve((0.,15.),t_eval=np.array([15.])).state[-1]; go("  start on the way down (15 d)",p,e,sh)
e=p.solve((0.,100.),t_eval=np.array([100.])).state[-1]; go("  start on the way down (100 d)",p,e,sh)
i=asm.species_index["XB_A"]
for a in (1e-3,1e-6,1e-9,1e-12): go(f"  start with XB_A {a:g}",p,r.state.at[i].set(a),sh)
for Q in (95.,60.,30.,20.):
  q=cstr("d",Q=Q); go(f"tank Q {Q:g}",q,None,sh)
for tu in ("h","min"): 
  q=cstr(tu); go(f"clock {tu}, feed Q/24..",q,None,sh)
for tu in ("h",):
  q=Plant("c",time_unit=tu); q.add_unit(CSTRUnit("t",asm,100.,["in"],conditions={"T":293.15})); q.add_influent("feed",asm.influent({"SS":60.,"SNH":30.,"SALK":7.,"SO":8.},Q=100.),to="t.in"); go(f"clock {tu}, Q as is",q,None,sh)
q=dig(("dig","dig2")); s2=[("dig","X_ac"),("dig2","X_ac")]
for s in range(8): go(f"two digesters seed {s}",q,moved(q,s,.2),s2)
