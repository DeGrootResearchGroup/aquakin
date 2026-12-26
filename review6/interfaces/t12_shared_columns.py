"""Which state columns share the time column's colour, and have entries in the rows a feed change reaches (tank t0)."""
import sys; sys.argv=["x","1.0","5.0"]
import re,pathlib
src=pathlib.Path("t10_time_column_grad.py").read_text().split("ks=(")[0]; exec(src)
p._colored.adjoint_jacobian_builder(0.,1e-8,1e-8); rf=p._colored._adjoint_builder[4]
pat=np.asarray(rf.pattern)!=0; col=np.asarray(rf.color_of); names=[f"{u}.{s}" for u in p._state_layout for s in a.species]+["TIME"]
o,n=p._state_layout["t0"]
print(aquakin.__file__,"colours",col.max()+1)
sh=[j for j in np.flatnonzero(col==col[-1]) if j!=len(names)-1]
print("share:",[names[j] for j in sh]); print("rows of t0 hit:",[(names[i],names[j]) for j in sh for i in range(o,o+n) if pat[i,j] and i!=j or (pat[i,j])])
