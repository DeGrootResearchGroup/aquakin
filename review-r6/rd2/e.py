import sys; sys.path.insert(0,'ex'); sys.argv=['x']
import numpy as np, aquakin, aquakin.integrate.experiment_design as ed
o=ed._slsqp_design
def w(vg,x0,scale,sign,layout,window,mi,tol):
    def v(x):
        try: r=vg(x)
        except Exception as e: print('CRASH at x',np.array(x),'times',window.lo+window.span*np.array(x)[:8],'min gap',np.diff(np.array(x)[:8]).min()*window.span,type(e).__name__); raise SystemExit
        print('f=%.4f |g|=%.3g'%(float(r[0]),np.abs(np.asarray(r[1])).max()),'times',np.round(window.lo+window.span*np.array(x)[:8],3),'dose x',np.round(np.array(x)[8:],3)); return r
    print('scale',scale,'gap',window.gap); return o(v,x0,scale,sign,layout,window,mi,tol)
ed._slsqp_design=w
print(aquakin.__file__)
import ozone_demand_design as z; 
try: z.main(None)
except SystemExit: pass
