"""Run: source /opt/trial/activate; python final.py   (~2 min; fit.json comes from fit.py)"""
import aquakin
from scen import *
def summary(name, tag, T=35., **k):
    r = scenario(tag, T=T, **k); show(name, r)
    ch4 = r["t"][:, 0]*r["t"][:, 1]/100; b = r["base"][0]*r["base"][1]/100
    print(f"      share of final CH4 gain at each day: " + ", ".join(f"d{t:.0f} {100*(c-b)/(ch4[-1]-b):.0f}%" for t, c in zip(te, ch4) if t <= 45),
          f"| peak VFA {r['t'][:,2].max():.0f} lowest pH {r['pHt'].min():.2f}", flush=True)
summary("A 165 m3/d, 35 C", "KS_0.25")
summary("A cautious (slow methanogens)", "km_0.15")
summary("B 165 m3/d, 31 C", "KS_0.25", T=31.)
summary("B cautious", "km_0.25", T=31.)
summary("B worst", "km_0.15", T=31., th_h=1.07, th_m=1.10, xK=1.85)
