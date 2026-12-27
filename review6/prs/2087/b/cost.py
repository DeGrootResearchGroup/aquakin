"""Repeating expressions that do little: accuracy, steps and time."""
from c import *
m=tiny(); D=5.; lam=5.1
C=[("20+2*sin(2*pi*t)",365.3),("20+2*sin(2*pi*mod(t,1))",365.3),("20+2*sin(2*pi*(t-floor(t)))+ 0*mod(t,7)",365.3),("20+2*sin(2*pi*mod(t,1))",3650.3),("20+4*mod(t,1)*(1-mod(t,1))",365.3),("20+2*sin(2*pi*floor(t*24)/24)",365.3),
("20+0.02*step(0.5/24-mod(t,1/24))",365.3),("20+0.0001*step(0.5/144-mod(t,1/144))",365.3),("20+0.00001*step(0.5/1440-mod(t,1/1440))",40.3),("20+0*mod(t,1/144)",365.3),("20+0*mod(t,1/1440)",100.3),("20+0.02*floor(t*144)/144",365.3),
("20*step(0.5/24-mod(t,1/24))",365.3),("20*step(0.5/144-mod(t,1/144))",365.3),("20*step(5-mod(t,7))",3650.3),("floor(20*100)/100+mod(5,3)",365.3)]
for x,T in C:
    P=tank(m); P.add_influent("feed",InfluentExpression(m,Q=500.,composition={"A":x},time_unit="d"),to="a.in"); y0=lambda P:jnp.array([19.6,1.])
    for k in ({},{"forward_fast":True}):
        r,st,dt=run(P,(0.,T),**k); rep(f"{x} [0,{T:g}] {'ff' if k else ''}",r if isinstance(r,str) else float(r[-1,0]),conv(x,0,T,lam,D),st if not k else '-',dt)
