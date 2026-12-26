"""What the new rule lets through. RIGHT: each plant solves, and saves, the tank it was built with, or refuses."""
src=open("reuse.py").read().split("right=[no(")[0]; exec(src); import copy,gc,pathlib
RR={r:no(plant(tank(r))) for r in(1000.,4000.,5000.,9000.)}; print("RIGHT by recycle",RR)
val=lambda x:next((r for r,v in RR.items() if v==x),x)
D=pathlib.Path(tempfile.mkdtemp())
def saved(p): f=D/"f.yaml"; p.to_spec(f); return val(no(Plant.from_spec(f)))
def go(p): return val(no(p))
def tr(n,f):
    try: r=f()
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:420]}"
    print(f"{n:62}",r,flush=True)
def two(r=9000.):
    tk=tank(1000.); p=plant(tk); tk.internal_recycle=r; q=plant(tk); return tk,p,q
tr("A edit meant for p1, then p2 takes it: p1 solves (built 1000)",lambda:go(two()[1]))
tr("A same, p1 saved and reopened",lambda:saved(two()[1])); tr("A same, p2 / p2 saved",lambda:(lambda t:(go(t[2]),saved(t[2])))(two()))
tr("B edit, p1 solved at once (agreed: refused)",lambda:(lambda tk:(lambda p:(setattr(tk,'internal_recycle',9000.),go(p)))(plant(tk)))(tank(1000.)))
def c():
    tk,p,q=two(); tk.internal_recycle=5000.; o=[]
    for x in(p,q):
        try: o.append(go(x))
        except Exception as e: o.append(type(e).__name__)
    return o
tr("C third edit 5000 after p1=1000 p2=9000: p1, p2",c)
def c2():
    tk,p,q=two(); tk.internal_recycle=1000.; o=[]
    for x in(p,q):
        try: o.append(go(x))
        except Exception as e: o.append(type(e).__name__)
    return o
tr("C back to 1000 (p2 has 9000): p1, p2",c2)
def c3():
    tk=tank(1000.); P=[plant(tk)]
    for r in(4000.,9000.): tk.internal_recycle=r; P.append(plant(tk))
    tk.internal_recycle=4000.; o=[]
    for x in P:
        try: o.append(go(x))
        except Exception as e: o.append(type(e).__name__)
    return o
tr("C three plants 1000,4000,9000, tank set back to 4000",c3)
def g():
    tk,p,q=two(); del q; gc.collect(); return go(p)
tr("D p2 garbage-collected, never solved: p1",g)
def d():
    tk=tank(1000.); p=plant(tk); tk.internal_recycle=9000.
    try: p.add_unit(tk)
    except Exception as e: print("     (second add refused:",str(e)[:80],")")
    return go(p)
tr("D tank edited, then add_unit to the SAME plant fails: p1",d)
def d2():
    tk=tank(1000.); p=plant(tk); tk.internal_recycle=9000.; q=Plant('z',time_unit='d'); q.add_unit(CSTRUnit('basin_aer',a,volume=1.,input_port_names=['in'],conditions={'T':293.15}))
    try: q.add_unit(tk)
    except Exception as e: print("     (add to p2 refused:",str(e)[:80],")")
    return go(p)
tr("D p2 refused the tank (name clash): p1",d2)
def e():
    tk=tank(1000.); p=plant(tk); r=copy.deepcopy(p); tk.internal_recycle=9000.; return go(r)
tr("E deepcopy of p1, tank then edited: copy solves",e)
def e2():
    tk=tank(1000.); p=plant(tk); tk.internal_recycle=9000.; r=copy.deepcopy(p); return go(r)
tr("E tank edited, then deepcopy of p1: copy solves",e2)
def e3():
    tk,p,q=two(); r=copy.deepcopy(p); return go(r),go(p),saved(r)
tr("E p2 has the edit, deepcopy of p1: copy, p1, copy saved",e3)
def e4():
    tk=tank(1000.); p=plant(tk); no(p); tk2=copy.deepcopy(tk); tk2.internal_recycle=9000.; return go(plant(tk2)),go(p)
tr("E deepcopy of the tank edited: p2, p1",e4)
def e5():
    import dataclasses; tk=tank(1000.); p=plant(tk); t2=dataclasses.replace(tk,internal_recycle=9000.); return go(plant(t2)),go(p)
tr("E dataclasses.replace of the tank: p2, p1",e5)
def T(c): return ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions=c,aeration=Aeration(kla=120.),internal_recycle=1000.)
W=no(plant(T({'T':283.15})))
tv=lambda p:{RR[1000.]:'warm',W:'cold'}.get(no(p),no(p))
def f1():
    c={'T':293.15}; p=plant(T(c)); c['T']=283.15; q=plant(T(c)); f=D/"g.yaml"; p.to_spec(f); return tv(p),tv(q),"p1 file",tv(Plant.from_spec(f)),"p1 T",p.default_parameters()[p.parameter_index("basin_anox.T")] if "basin_anox.T" in p.parameter_names() else ""
tr("F shared conditions dict changed, p2 built: p1,p2,p1 saved",f1)
def f2():
    c={'T':293.15}; p=plant(T(c)); c['T']=283.15; return tv(p)
tr("F shared dict changed, p1 solved first (agreed: refused)",f2)
def f3():
    c={'T':293.15}; p=plant(T(c)); c['T']=283.15; h=Plant('n',time_unit='d'); h.add_unit(CSTRUnit('u',a,volume=5.,input_port_names=['in'],conditions=c)); return tv(p)
tr("F dict changed and given to a CSTR of another plant: p1",f3)
def f4():
    c={'T':293.15}; t1=T(c); p=plant(t1); c['T']=283.15; t2=ActivatedSludgeTank('other',a,zones=[TankZone('z',500.)],conditions=c); h=Plant('n',time_unit='d'); h.add_unit(t2); return tv(p)
tr("F dict changed, taken by a tank of ANOTHER NAME and kind: p1",f4)
def g1():
    tk=tank(1000.); p=plant(tk); tk.internal_recycle=9000.; q=plant(tk); p.units['basin_recycle'].output_port_flows={'internal_recycle':5000.}; return go(p),saved(p),go(q)
tr("G p1's own pump edited to 5000 after p2 took 9000: p1,file,p2",g1)
def g2():
    tk=tank(1000.); p=plant(tk); tk.zones[0]=TankZone('anox',900.) if isinstance(tk.zones,list) else 0; q=plant(tk); return go(p),no(q)
tr("G zone replaced in tank.zones, p2 built: p1, p2",g2)
def two_edits():
    tk=tank(1000.); p=plant(tk); tk.internal_recycle=9000.; tk.aeration=Aeration(kla=50.); q=plant(tk); tk.aeration=Aeration(kla=120.); 
    o=[]
    for x in(p,q):
        try: o.append(go(x))
        except Exception as e: o.append(str(e)[:120])
    return o
tr("G two settings, p2 takes both, one put back: p1, p2",two_edits)
tr("H message in full",lambda:(lambda tk:(lambda p:(setattr(tk,'internal_recycle',9000.),go(p)))(plant(tk)))(tank(1000.)))
import time
t0=time.time(); tk=tank(1000.); L=[]
for i in range(300): tk.internal_recycle=1000.+i; q=Plant('w',time_unit='d'); q.add_unit(tk); L.append(q)
print("300 plants of one tank, s:",round(time.time()-t0,2))
