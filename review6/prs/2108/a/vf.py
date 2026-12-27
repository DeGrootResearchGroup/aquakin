import vjp,sys; from fa import *; vjp.patch(record=True)
for c in sys.argv[1:]:
    vjp.REC.clear(); go(c); z=sorted(vjp.REC,reverse=True)[:1]; print(TREE,c,'reverse check, largest mismatch over',len(vjp.REC),'stages',z,flush=True); jax.clear_caches()
