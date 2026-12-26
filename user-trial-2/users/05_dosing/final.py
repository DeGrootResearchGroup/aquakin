"""Final comparison: dose for TP = 0.80 mg/L, costs.  python final.py [--sens]"""
import sys, math
from s8 import *
TARGET=0.80
def dose(c,kind,x0,x1,**kw):
    f=lambda x:c.run(**{kind:x},**kw)[1]["TP"]-TARGET
    f0,f1=f(x0),f(x1)
    for _ in range(4):
        if abs(f1)<.004: break
        x0,x1,f0=x1,max(200.,x1-f1*(x1-x0)/(f1-f0)),f1
        f1=f(x1)
    return x1
def cost(r,fe=0,ac=0):
    chem=365*(fe*.35+ac*.95); sl=365*r["sludge"]*.45
    return chem,sl,chem+sl
def line(tag,r,b,fe=0,ac=0):
    print(f"=> {tag}: FeCl3 {fe:.0f} L/d = {fe*FE_KG_L:.0f} kg Fe/d; acetic {ac:.0f} L/d = {ac*AC_KG_L:.0f} kg COD/d; extra sludge {r['sludge']-b['sludge']:.0f} kg/d; "
          "chem ${:,.0f} + sludge ${:,.0f} = ${:,.0f}/yr".format(*cost(r,fe,ac)),flush=True)
if __name__=="__main__":
    print("kg Fe/L",FE_KG_L,"kg COD/L",AC_KG_L,"feed",FEED)
    c=Case()
    if "--sens" not in sys.argv:
        b=c.run()[1]; line("a none",b,b)
        up=lambda x:50*math.ceil(x/50-.02)
        fe=up(dose(c,"fe",2700,3000)); r=c.run(fe=fe)[1]; line("b ferric",r,b,fe=fe)
        ac=up(dose(c,"ac",1000,1200)); r=c.run(ac=ac)[1]; line("c acetic",r,b,ac=ac)
    else:
        for tag,o in [("kPRE x2",dict(kPRE=2.))]:
            x=dose(c,"fe",2000,2500,over=o,tag=tag); r=c.run(fe=x,over=o)[1]; line(tag,r,r,fe=x)
        for tag,o in [("bPAO+20%",dict(bPAO=.24)),("qPHA-25%",dict(qPHA=2.25))]:
            x=dose(c,"ac",1300,1700,over=o,tag=tag); r=c.run(ac=x,over=o)[1]; line(tag,r,r,ac=x)
