"""Saved statistics of an SBR against a figure by hand (the plant of #1902): B = 100 g/m3 always, 400 m3 decanted four times a day: 160 000 g/d, Q 1600 m3/d.
Second: a soluble falling through the decant (A->B): flow-weighted mean in closed form."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/gaps')
from gp import *
import shutil,yaml,math; D=pathlib.Path('/tmp/claude-0/s/258095737608/scratchpad/r6/refute_gaps/saved'); h=1/24; print(aquakin.__file__)
def mk(cf,fr=.5,q=1600.):
    PH=[SBRPhase('fill',h,feed=True),SBRPhase('react',3*h),SBRPhase('settle',h,settle=True),SBRPhase('decant',h,decant=True)]
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(SBRUnit('u',m,PH,full_volume=1000.,feed_flow=None,decant_flow=9600.,settling=InterfaceSettling(v_settle=100.,area=200.),feed='continuous',initial_fraction=.5,conditions={'T':293.15},initial_concentrations=jnp.asarray([0.,100.])))
    p.add_influent('f',cf,to='u'); p.register_stream('effluent','u.effluent'); return p
p=mk(m.influent({'B':100.},Q=1600.))
for n,te in (('hourly',np.linspace(0,2,49)),('30 min',np.linspace(0,2,97)),('15 min',np.linspace(0,2,193)),('3 min',np.linspace(0,2,961))):
    s=p.solve((0.,2.),jnp.asarray(te)); shutil.rmtree(D,ignore_errors=True); w=s.save(D,streams=['effluent']); R=aquakin.load_results(D); r=R.read('streams',columns=['effluent.B','effluent.Q'],stats=True)
    y=yaml.safe_load((D/'statistics.yaml').read_text())['tables']['streams']; ev=p.evaluate(s,settings=aquakin.EvaluationSettings(channels=('B',)))
    st=y['streams']['effluent']; print(n,'load',round(st['load']['B']),st.get('load_units'),'RIGHT 160000; Q mean',round(y['stats']['effluent.Q']['time_mean']),'RIGHT 1600; fw',round(st['flow_weighted']['B'],2),'| evaluate kg/d',round(ev.effluent['B']['load'],1),'| mentions of a note:',[k for k in r if 'note' in k])
# reacting: varies between phases, slow saves
p=mk(InfluentExpression(m,Q=1600.,composition={'A':'300*(1+sin(8*pi*t))','B':0.})); g=p.solve((0.,4.),jnp.linspace(0,4,8001)); e=p.stream(g,'effluent'); t=np.asarray(g.t); ph=np.mod(t+1e-9,.25); on=(ph>5*h-1e-6)&(ph<6*h-1e-6); print('reacting A: RIGHT fw (mean over the decants by the schedule, constant flow)',np.asarray(e.C)[on,0].mean())
for n in (97,193,385):
    s=p.solve((0.,4.),jnp.linspace(0,4,n)); shutil.rmtree(D,ignore_errors=True); s.save(D,streams=['effluent']); st=aquakin.load_results(D).read('streams',columns=['effluent.A'],stats=True)['streams']['effluent']; print(' ',n,st, 'evaluate',p.evaluate(s,settings=aquakin.EvaluationSettings(channels=('A',))).effluent['A'])
shutil.rmtree(D,ignore_errors=True)
