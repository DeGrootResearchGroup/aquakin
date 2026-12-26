import warnings; warnings.simplefilter("ignore")
import aquakin, re, yaml
from aquakin.core.parser import parse_rate_expression as p
from aquakin.utils import latex
for t in ("pH_switch(0 - log(K)/2.303)","pH_switch(pKa+1)","monod_ratio([XS], [XH] + [XPAO], KX)"):
    n=p(t); print(t,"->", n.to_latex() if hasattr(n,"to_latex") else [f for f in dir(latex) if "latex" in f])
m=aquakin.load_model("adm1"); s=m.to_latex() if hasattr(m,"to_latex") else ""
i=str(s).find("10^{"); print(str(s)[max(0,i-60):i+260])
from aquakin.core.nodes import *
import inspect, aquakin.core.nodes as N
print([ (k, v.__doc__.strip().split("\n")[0]) for k,v in vars(N).items() if k.startswith("pHSwitch")])
