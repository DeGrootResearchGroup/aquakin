"""pytest plugin: on each plant solve / steady state, log what missing_solids_warnings says."""
import aquakin, json
from aquakin.plant import Plant
from aquakin.plant.solids_check import missing_solids_warnings
import aquakin.plant.performance as pf
LOG="/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2112/spy.log"
def wrap(n):
    f=getattr(Plant,n)
    def g(self,*a,**k):
        r=f(self,*a,**k)
        try:
            w=missing_solids_warnings(self); open(LOG,"a").write(json.dumps([n,self.name,w])+"\n")
        except Exception as e: open(LOG,"a").write(json.dumps([n,self.name,"EXC "+type(e).__name__+str(e)[:200]])+"\n")
        return r
    setattr(Plant,n,g)
for n in ("solve","steady_state"): wrap(n)
