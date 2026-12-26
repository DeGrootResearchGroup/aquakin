"""to_dataframe on a chlorine contact tank (state: the chlorine residual only), a splitter/mixer (no state). RIGHT: A=5, B=0 in the water; residual 2.61."""
from uv_bypass import *
for u in ('cl','mx','uv','sp'):
    try: print(u,'GOT',s.to_dataframe(u,units_in_columns=True).tail(1).to_dict('records'),'RIGHT',dict(zip(m.species,np.asarray(p.stream(s,u+'.'+p.units[u].output_ports[0]).C)[-1])))
    except Exception as e: print(u,type(e).__name__,str(e)[:200])
