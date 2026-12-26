"""Carbon dose under nitrate control into a CSTR, varying flow, uneven saves, solved with time_unit h and d on a plant in d.
RIGHT: carbon = solve-integrated dose (boundary_flux) and evaluate must be the same on either solution clock; the load likewise from the integrated outlet flux."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
m=aquakin.load_model('asm1')
p=aquakin.Plant('c',time_unit='d')
p.add_unit(DosingUnit('carbon',Reagent.from_species(m,SS=400000.),setpoint=5.,measured_species='SNO',sensor='anox',Kp=-0.1,Ti=0.1,Tt=0.05,flow_offset=0.5,flow_min=0.,flow_max=3.))
p.add_unit(MixerUnit('mx',['a','r'],m))
p.add_unit(aquakin.CSTRUnit('anox',m,volume=800.,input_port_names=['in'],conditions={'T':288.15}))
p.add_unit(aquakin.CSTRUnit('aer',m,volume=1500.,input_port_names=['in'],conditions={'T':288.15},aeration=aquakin.Aeration(do_setpoint=2.,kla_max=300.,alpha=.7,temperature_correction=True)))
p.add_unit(SetpointSplitter('ir',m,{'rec':4000.},remainder_port='fwd'))
p.add_unit(MBRUnit('mbr',m,volume=300.,waste_flow=100.,aeration=aquakin.Aeration(kla=100.),conditions={'T':288.15}))
comp=dict(SI=30.,SS=30.,XI=50.,XS=100.,XB_H=30.,SNH='30+10*sin(2*pi*t-0.5)',SND=7.,XND=10.,SALK=9.)
p.add_influent('feed',InfluentExpression(m,Q='1000+500*sin(2*pi*t)',composition=comp,T='288.15+2*sin(2*pi*t)'),to='mx.a')
for a,b in (('mx','carbon'),('carbon','anox'),('anox','aer'),('aer','ir'),('ir.rec','mx.r'),('ir.fwd','mbr')): p.connect(a,b)
p.register_stream('effluent','mbr.permeate'); p.register_stream('wastage','mbr.waste'); p.register_stream('internal_recycle','ir.rec')
y0=p.solve(t_span=(0,6),t_eval=jnp.array([0.,6.])).state[-1]
te=np.linspace(0,2,401)
S=lambda f:aquakin.EvaluationSettings(window=(0.5*f,1.5*f),limits=(aquakin.Limit('effluent','TN',5.,basis='load',period=.5*f),aquakin.Limit('effluent','SNO',5.,period=.25*f)))
out=[]
for u,f in (('d',1.),('h',24.)):
    s=p.solve(t_span=(0,2*f),t_eval=jnp.asarray(te*f),y0=y0,balance=True,time_unit=u); e=p.evaluate(s,settings=S(f))
    print(u,{k:(round(v['mean'],5),round(v['load'],5)) for k,v in e.effluent.items()},e.energy,e.sludge,e.dosing); print([(r.value,r.unit,r.worst_start,r.periods) for r in e.compliance]); mb=p.mass_balance(s); print({k:(mb[k].inflow,mb[k].imbalance) for k in('COD','N')})
    i0,i1=[int(np.argmin(abs(te-x))) for x in(.5,1.5)]; b=s.boundary_flux.rows(np.array([i0,i1]))
    print(' RIGHT carbon',float(b.over_window('dose','carbon').sum())/1e3,'COD load', float(b.over_window('outlet',('mbr','permeate'))[:7].sum())/1e3, 'O2 transfer', float(b.over_window('oxygen','aer').sum()))
