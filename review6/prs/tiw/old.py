from aquakin.plant import Plant
try: Plant.from_spec("tiw/new.yaml"); print("opened")
except Exception as e: print(type(e).__name__,str(e)[:300])
