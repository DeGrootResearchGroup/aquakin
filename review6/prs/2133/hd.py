src=open('advice.py').read().split("adv(cs,ctl)")[0]; exec(src)
def T2(A): return ActivatedSludgeTank('basin',a,zones=[TankZone('anox',500.),TankZone('aer',800.,aerated=True)],conditions={'T':293.15},aeration=A)
def gp2(tk,u,c): p=Plant('w',time_unit=u); p.add_unit(tk); p.add_influent('feed',a.influent(F,Q=2000./c),to='basin.in'); return p
no2=lambda p,c:round(float(p.stream(p.solve((0.,.5*c),t_eval=jnp.array([0.,.25*c,.5*c]),rtol=1e-8),'basin.out').C_named('SNO')[-1]),4)
print('fresh d',no2(gp2(T2(Aeration(do_setpoint=2.)),'d',1.),1.),'fresh h',no2(gp2(T2(Aeration(do_setpoint=2.)),'h',24.),24.),'kla d',no2(gp2(T2(Aeration(kla=100.)),'d',1.),1.),'kla h',no2(gp2(T2(Aeration(kla=100./24)),'h',24.),24.))
import inspect,aquakin.plant as AP; print(inspect.signature(AP.Reagent))
p=gp2(T2(Aeration(do_setpoint=2.)),'d',1.); ts_=jnp.linspace(0,.2,5); p.solve((0.,.2),t_eval=ts_)
z=[]; 
for _ in range(60): s=time.perf_counter(); jax.block_until_ready(p.solve((0.,.2),t_eval=ts_).state); z.append(time.perf_counter()-s)
w=[]; 
y=p.initial_state()
for _ in range(60): s=time.perf_counter(); jax.block_until_ready(p.derivative(y,t=0.)); w.append(time.perf_counter()-s)
print('repeated solve ms: min',round(1e3*min(z),2),'median',round(1e3*np.median(z),2),'derivative median',round(1e3*np.median(w),2))
