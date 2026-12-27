"""Forms of a repeating expression in a feed's composition. A tank renewed 5/d, quiet between pulses."""
from c import *
m=tiny(); D=5.; lam=D+.1
C=[("100*step(0.02 - mod(t, 1))",0,40.05),("100*step(mod(t-0.3,1) - 0.98)",0,40.35),("100*step(0.02 - mod(t-0.3,1))",0,40.35),("100*step(0.02 - mod(t+7.77,1))",0,40.27),
("100*step(0.02 + mod(t, -1))",0,40.05),("100*step(-0.98 - mod(t, -1))",0,40.05),
("100*step(0.02-mod(t,1))*step(5 - mod(t,7))",0,43.05),("100*step(0.02-mod(t,1)) + 50*step(0.03-mod(t-0.4,1.7))",0,40.05),
("100*(step(0.02-mod(t,1)) - step(0.01-mod(t,1)))",0,40.05),
("100*step(mod(t,1)-0.5)*step(0.52-mod(t,1))",0,40.56),("100*(floor(t)-floor(t-0.02))",0,40.05),
("100*step(0.01 - abs(mod(t,1)-0.5))",0,40.55),("100*step(min(mod(t,1)-0.5, 0.52-mod(t,1)))",0,40.56),("100*step(0.0005 - abs(mod(t,1)-0.9))",0,40.95),
("100*step(0.02 - mod(mod(t,7),1))",0,40.05),("100*step(0.02 - mod(mod(t,1),0.25))",0,40.05),("100*step(sin(2*pi*t) - 0.998)",0,40.3),
("100*step(0.02 - mod(t,1) + 0*mod(t,3))",0,40.05),("100*step(mod(t,1)*mod(t,1) - 0.96)",0,41.01),("100*step(0.02 - (t - floor(t)))",0,40.05),("100*floor(1.02 - mod(t,1))",0,40.05),
("100*step(0.02 - mod(t,1))",1e5,1e5+20.05),("100*step(0.02 - mod(t,0.1))",1e5+.03,1e5+20.05),("100*step(0.02 - mod(t,1))",-20.3,20.05),("100*step(0.02 - mod(t,1))",3.,40.),("100*step(0.02 - mod(t,1))",3.02,40.02)]
sel=C if len(sys.argv)<2 else [C[int(i)] for i in sys.argv[1].split(",")]
for x,a,b in sel:
    P=tank(m); P.add_influent("feed",InfluentExpression(m,Q=500.,composition={"A":x},time_unit="d"),to="a.in")
    r,st,dt=run(P,(a,b)); rep(f"{x} [{a:g},{b:g}]",r if isinstance(r,str) else float(r[-1,0]),conv(x,a,b,lam,D),st,dt)
