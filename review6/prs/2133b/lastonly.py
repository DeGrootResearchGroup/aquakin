"""A plant built since HAS taken the change, yet the first plant is refused. RIGHT: 8.848846 (built at recycle 1000), as main."""
src=open("reuse.py").read().split("right=[no(")[0]; exec(src)
def tr(n,f):
    try: print(n,f())
    except Exception as e: print(n,type(e).__name__,str(e)[:110])
tk=tank(1000.); ps=[]
for r in(1000.,4000.,9000.): tk.internal_recycle=r; ps.append(plant(tk))
tk.internal_recycle=4000.   # the best one, set for the next step; plant 2 has it
tr("sweep of 3, tank then set back to 4000; plant 1:",lambda:no(ps[0])); tr("   plant 3:",lambda:no(ps[2]))
tk.internal_recycle=1000.; tr("tank restored to 1000 after the sweep; plant 1:",lambda:no(ps[0])); tr("   plant 2 (right 6.792245):",lambda:no(ps[1]))
c={'T':293.15}; T=ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions=c,aeration=Aeration(kla=120.),internal_recycle=1000.)
p=plant(T); c['T']=283.15; q=Plant('n',time_unit='d'); q.add_unit(CSTRUnit('u',a,volume=5.,input_port_names=['in'],conditions=c)); tr("shared dict changed and taken by a plain CSTR of plant 2; plant 1:",lambda:no(p))
