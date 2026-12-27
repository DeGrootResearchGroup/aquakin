"""structural pattern only: entries, greedy colours, time to build"""
from plants import *
from aquakin.integrate.colored_jacobian import greedy_color
for c in sys.argv[1:]:
    p,y0,_=make(c); p.default_parameters(); p.initial_state(); s=time.time(); P=p._colored._structural_plant_pattern(); a=time.time()-s; w=None
    if TREE[:4]!='main':
        from aquakin.plant.wiring_pattern import wiring_pattern
        s=time.time(); W=wiring_pattern(p); w=(int(W.sum()),round(time.time()-s,1))
    print(TREE,c,'n',P.shape[0],'nnz',int(P.sum()),'colours',int(np.max(greedy_color(P)))+1,f'{a:.1f}s','wiring',w,flush=True)
