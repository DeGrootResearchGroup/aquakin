from p10 import *
p = build(); p.units["pi"].Kp = 30.; p.units["pi"].setpoint = 4.
rows(p, ctl if 0 else ["pi.setpoint", "pi.Kp", "cd.a0", "cw.g", "clar.underflow_Q", "clar.capture_efficiency", "ab.r.k"])
