# monkeypatch: points repeated at a switch counted once; TOL "window" scales with the window only, "clock" as the split does
from aquakin.plant import n2o as nn
from aquakin.plant.phase_switches import switches_in, SWITCH_OFFSET
OLDN=nn._rests_on_spacing
def curef(kind):
    def g(plant,sol,rate):
        t=np.asarray(sol.t_native,float); y=np.asarray(rate,float); tol=3*SWITCH_OFFSET*((t[-1]-t[0]) if kind=="window" else max(t[-1]-t[0],np.abs(t).max())); d=0.
        ph=np.searchsorted(switches_in(plant,t[0],t[-1]),t,side="right")
        for q in np.unique(ph):
            at=np.flatnonzero(ph==q); at=at[np.r_[True,np.diff(t[at])>tol]]; h=np.unique(np.append(at[::2],at[-1])); f=np.trapezoid(y[at],t[at]); c=np.trapezoid(y[h],t[h]) if h.size<at.size else 0.; d+=abs(f-c)
        T=np.trapezoid(np.abs(y),t); return d/T if T>0 else 0.
    return g
def band(plant,sol,rate):   # a monotone rate's integral lies within +-1/2 sum |dy| dt of the trapezoid
    t=np.asarray(sol.t_native,float); y=np.asarray(rate,float); ph=np.searchsorted(switches_in(plant,t[0],t[-1]),t,side="right"); same=np.diff(ph)==0
    T=np.trapezoid(np.abs(y),t); return .5*float(np.sum((np.abs(np.diff(y))*np.diff(t))[same]))/T if T>0 else 0.
def alt(plant,sol,rate):   # leave out the odd points, then the even ones; take the larger change of each phase
    t=np.asarray(sol.t_native,float); y=np.asarray(rate,float); tol=4*SWITCH_OFFSET*max(t[-1]-t[0],np.abs(t).max()); d=0.; I=lambda i:np.trapezoid(y[i],t[i])
    ph=np.searchsorted(switches_in(plant,t[0],t[-1]),t,side="right")
    for q in np.unique(ph):
        at=np.flatnonzero(ph==q); at=at[np.append(np.diff(t[at])>tol,True)]
        if at.size<3: d+=abs(I(at)); continue
        d+=max(abs(I(at)-I(np.unique(np.r_[at[0],at[k::2],at[-1]]))) for k in (0,1))
    T=np.trapezoid(np.abs(y),t); return d/T if T>0 else 0.
