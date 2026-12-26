from sbr_mk import *
warnings.simplefilter("always")
print(aquakin.__file__)
for spec in ("old","new"):
    p=Plant.from_spec(f"2118/spec_{spec}.yaml")
    for f in ("old","new"):
        for cls in ("load",):
            try:
                s=aquakin.PlantSolution.load(f"2118/sol_{f}.npz",p) if hasattr(aquakin,"PlantSolution") else aquakin.plant.PlantSolution.load(f"2118/sol_{f}.npz",p)
                e,q=solids(s,"effluent"); print(spec,f,"loaded",s.state.shape,np.nanmax(e*(q>0)))
            except Exception as e: print(spec,f,type(e).__name__,str(e)[:300])
