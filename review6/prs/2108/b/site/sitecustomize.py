
import sys, importlib.abc, importlib.util
class F(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path,target=None):
        if name!="aquakin.plant.colored": return None
        sys.meta_path.remove(self); s=importlib.util.find_spec(name); ex=s.loader.exec_module
        def run(m):
            ex(m); import numpy as np
            m.wiring_pattern=lambda p:np.zeros((p._total_state_size,)*2,dtype=bool); m._times_inputs_change=lambda *a,**k:[]; print("PATTERN BROKEN",file=sys.stderr)
        s.loader.exec_module=run; return s
sys.meta_path.insert(0,F())
