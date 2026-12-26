"""Statistics of a saved SBR run (load_results(...).read('streams', stats=True)) against plant.evaluate of the same solution and a fine solve. RIGHT: trapezoid over 2001 saves."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/combos')
from gp import *
import shutil
p=sbr(); D=pathlib.Path('saved_sbr')
f=p.solve((0.,4.),jnp.linspace(0,4,4001)); e=p.stream(f,'effluent'); t=np.asarray(f.t); Q=np.asarray(e.Q); A=np.asarray(e.C)[:,0]; L=np.trapezoid(Q*A,t)/4; print('RIGHT load',L/1000,'fw mean',L*4/np.trapezoid(Q,t),'Q mean',np.trapezoid(Q,t)/4)
for n in (97,49,33):
    s=p.solve((0.,4.),jnp.linspace(0,4,n)); shutil.rmtree(D,ignore_errors=True); s.save(D,streams=['effluent']); R=aquakin.load_results(D); r=R.read('streams',columns=['effluent.A','effluent.Q'],stats=True); ev=p.evaluate(s,settings=aquakin.EvaluationSettings(channels=('A',))).effluent['A']
    print(n,'saves: saved statistics load',r['streams']['effluent']['load'],'fw',r['streams']['effluent']['flow_weighted'],'Q time_mean',r['stats']['effluent.Q']['time_mean'],'| evaluate',ev['load'],ev['mean'])
