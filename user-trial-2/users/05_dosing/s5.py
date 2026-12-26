from run05 import *
for Qw in(150,200,250,300):
    t=time.time(); p=make(Qw=Qw); ss=solve(p); show(f"Qw={Qw}",report(p,ss)[0],t)
p=make(Qw=200); print([n for n in p.parameter_names() if "." in n and not n.startswith("asm2d")] if callable(p.parameter_names) else [n for n in p.parameter_names][-60:])
