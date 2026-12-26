"""An SBR's effluent limit (max, percentile, time_above) is judged on the tank's contents while nothing is discharged.
RIGHT: the same statistic, by numpy, over the saved times at which effluent.Q > 0 (a fine grid)."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/combos')
from plants import *
m=mod('asm1'); C={'T':288.15}
PH=[SBRPhase('fill',.1,feed=True),SBRPhase('react',.15,kla=240.),SBRPhase('settle',.05,settle=True),SBRPhase('decant',.1,decant=True),SBRPhase('waste',.01,waste=True),SBRPhase('idle',.09)]
p=aquakin.Plant('p',time_unit='d'); p.add_unit(SBRUnit('sbr',m,PH,full_volume=1500.,decant_flow=4500.,feed_flow=8000.,waste_flow=2000.,settling=InterfaceSettling(400.,200.),initial_fraction=.5,conditions=C,feed='storage',storage_volume=1500.,initial_concentrations=m.concentrations(SEED),storage_initial_concentrations=m.concentrations(FEED)))
p.add_influent('f',m.influent(FEED,Q=900.),to='sbr.feed'); p.register_stream('effluent','sbr.effluent'); p.register_stream('wastage','sbr.waste')
t=np.linspace(0,4,2001); s=p.solve((0.,4.),jnp.asarray(t)); e=p.stream(s,'effluent'); Q=np.asarray(e.Q); on=(Q>1e-6)&(t>=2)
from aquakin.plant import derived_TSS
X={'TSS':np.asarray(derived_TSS(e.C,m)),'SNH':np.asarray(e.C_named('SNH'))}
S=aquakin.EvaluationSettings(window=(2.,4.),limits=(Limit('effluent','TSS',30.,basis='max'),Limit('effluent','TSS',30.,basis='percentile',q=95),Limit('effluent','SNH',8.,basis='max'),Limit('effluent','SNH',5.,basis='time_above',allowed=.05),Limit('effluent','TSS',30.,basis='mean')))
ev=p.evaluate(s,settings=S); print('discharging',on.sum()/((t>=2).sum()))
R=[X['TSS'][on].max(),np.percentile(X['TSS'][on],95),X['SNH'][on].max(),(X['SNH'][on]>5).mean(),np.trapezoid((Q*X['TSS'])[t>=2],t[t>=2])/np.trapezoid(Q[t>=2],t[t>=2])]
for r,x in zip(ev.compliance,R): print(r.limit.channel,r.limit.basis,'GOT',round(r.value,3),'met' if r.passed else 'EXCEEDED','| RIGHT (while discharging)',round(float(x),3))
