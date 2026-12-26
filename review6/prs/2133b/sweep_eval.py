"""One tank object, solved inside the loop, the solutions evaluated after it. RIGHT: evaluated inside the loop."""
src=open('refuse.py').read().split("def cs(")[0]; exec(src)
tk=ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=Aeration(do_setpoint=2.),internal_recycle=1000.); runs=[];R=[]
E=lambda p,s:round(float(evaluate_plant(p,s).energy['aeration']),4)
for q in (1000.,5000.,9000.):
    tk.internal_recycle=q; p=Plant('w',time_unit='d'); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000.),to='basin.in'); s=p.solve((0.,.4),t_eval=ts); runs.append((p,s)); R.append(E(p,s))
print('RIGHT',R)
for q,(p,s) in zip((1000.,5000.,9000.),runs): t(f'GOT recycle {q}',lambda:E(p,s))
