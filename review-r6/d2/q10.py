import aquakin,jax.numpy as jnp,numpy as np
import aquakin.plant as ap
exec(open('q1.py').read().split('def loads')[0])
for u in 'dh':
    f=1. if u=='d' else 1/24
    p=aquakin.Plant('c',time_unit=u); p.add_unit(ap.TakacsClarifier('cl',m,area=1500.,height=4.,underflow_Q=18446*f)); p.add_influent('feed',m.influent({'XB_H':3000.,'XI':1000.,'SNH':2.},Q=36892.),to='cl.inlet')
    s=p.steady_state(); so=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None],plant=p,params=p.default_parameters())
    print(u,s.converged,[float(ap.derived_TSS(p.stream(so,x).C,m)[0]) for x in('cl.overflow','cl.underflow')])
for ff in (.4,40.):
    try:
        x=ap.IFASUnit('m',m,volume=1000.,input_port_names=['in'],specific_surface_area=500.,fill_fraction=ff,biofilm_thickness=1e-3,conditions={'T':293.15}); print('fill',ff,'ok')
    except Exception as e: print(ff,type(e).__name__,e)
for bf in (.7,70.):
    u=ap.ChlorineContactUnit('u',m,volume=100.,dose=2.,ct_per_log=15/1440,baffling_factor=bf); print('baffling',bf,'log removal',float(u.log_removal(2.,18446.)))
s=ap.StorageTank('st',m,volume=100.,output_flow=10.,initial_fraction=50.)
p=aquakin.Plant('c',time_unit='d'); p.add_unit(s); p.add_influent('feed',m.influent({'SNH':2.},Q=10.),to='st.in'); r=p.solve((0,5.),t_eval=jnp.linspace(0,5,6)); i=p.state_names()['st'].index('V'); print('V over time in a 100 m3 tank',np.asarray(r.state)[:,i],p.check())
# own-sum effluent load
