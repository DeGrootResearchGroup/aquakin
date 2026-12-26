import aquakin; R=aquakin.load_results("old060/res"); print(aquakin.__file__, float(R.unit("t").C_named("A")[-1]) if hasattr(R,"unit") else [ (a) for a in dir(R) if a[0]!="_"])
