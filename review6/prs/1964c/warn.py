"""A warning at the first compile() of a plant nobody edited: a subclass of a tank with an attribute of its own and an aeration."""
import warnings,aquakin
from aquakin.plant import *
m=aquakin.load_model("asm1")
class Tank(CSTRUnit):
    def __init__(self,name,volume,label="",**k): super().__init__(name,m,volume,["in"],conditions={"T":293.15},**k); self.label=label
for k in ({},{"aeration":Aeration(kla=50.)}):
    for ck in ("d","h"):
        p=Plant("p",time_unit=ck); p.add_unit(Tank("t",100.,"north",**k)); p.add_influent("f",InfluentSeries.constant(m,Q=100.),to="t.in")
        with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); p.compile(); print(list(k),ck,"nothing edited; warnings:",[str(x.message)[:230] for x in w])
