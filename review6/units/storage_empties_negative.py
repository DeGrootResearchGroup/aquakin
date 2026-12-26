"""A storage tank whose lower safety level is 0 (or below 1 %), pumped faster than it is fed.
RIGHT: a tank cannot hold less than no water; and solids in = out + change held (hand trapezoid / closed form)."""
from common import *
m=tiny(k=0.0,kh=0.0)
def run(ef, Q="1000*(1-step(t-0.5))+0.0+1000*step(t-1.5)"):
    p=Plant("p",time_unit="d")
    p.add_unit(StorageTank("st",m,volume=1000.0,output_flow=2000.0,empty_fraction=ef,initial_fraction=0.5))
    p.add_influent("in",InfluentExpression(Q=Q,composition={"A":"100+50*sin(2*pi*t)","X":200.},model=m),to="st.in")
    t=jnp.linspace(0,3,30001)
    s=p.solve((0.,3.),t_eval=t)
    y=np.asarray(s.state);V=y[:,-1]
    o=p.stream(s,"st.out");b=p.stream(s,"st.bypass")
    qi=np.where(np.asarray(t)<.5,1000.,np.where(np.asarray(t)<1.5,0.,1000.))
    T=np.asarray(t)
    din=np.trapezoid(qi*(100+50*np.sin(2*np.pi*T)),T)
    dout=sum(np.trapezoid(np.asarray(z.Q)*np.asarray(z.C)[:,0],T) for z in(o,b))
    print("empty_fraction",ef,"GOT min V",V.min(),"RIGHT >=0;  A in",din,"out",dout,"held",y[-1,0]*V[-1]-y[0,0]*V[0],"GOT closure",din-dout-(y[-1,0]*V[-1]-y[0,0]*V[0]),"RIGHT 0;","A range",y[:,0].min(),y[:,0].max(),"XI",y[:,2].min(),y[:,2].max())
import inspect; print(inspect.signature(InfluentExpression)) if len(__import__('sys').argv)>1 else None
for ef in (0.1,0.0,0.005): run(ef)
