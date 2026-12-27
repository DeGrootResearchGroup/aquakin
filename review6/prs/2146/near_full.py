from levels import *
import itertools
# level control 0.95..1.05 of full (45), at empty, from below and above; feed varying while full. Independent: own RK4 of the documented rule is not used; balances + limits only
f=45.
for sp in (.95,.98,.985,.99,.995,.999,1.,1.001,1.01,1.05):
    for v0 in (.5,1.05*.9):
        run(f"sp {sp} of full, start {v0*50:.2f}",level_setpoint=sp*f,level_gain=2.,output_flow_bias=10.,initial_fraction=v0)
run("sp below empty",level_setpoint=2.,level_gain=2.,output_flow_bias=10.); run("sp at empty 5",level_setpoint=5.,level_gain=2.,output_flow_bias=10.); run("sp 4.6 in empty band",level_setpoint=4.6,level_gain=2.,output_flow_bias=10.); run("sp 4.6, gain 200",level_setpoint=4.6,level_gain=200.,output_flow_bias=10.)
run("ctl max below feed",level_setpoint=44.,level_gain=2.,output_flow_bias=10.,output_flow_max=9.)
for a,w in ((.4,2.),(.95,2.),(.95,.2),(1.,.05)):
    g=lambda t,a=a,w=w:10*(1+a*np.sin(t/w)); run(f"full, feed ±{a} fast {w} rel 5",Q=g,output_flow=5.,initial_fraction=.9,ss=False); run(f"full, feed ±{a} {w} rel 10",Q=g,output_flow=10.,initial_fraction=.9,ss=False); run(f"full, feed ±{a} {w} ctl at 44.9",Q=g,level_setpoint=44.9,level_gain=5.,output_flow_bias=10.,initial_fraction=.9,ss=False)
    run(f"heat full feed ±{a} {w} rel 10",temp=True,T=lambda t:290+5*np.sin(t/7),Q=g,output_flow=10.,initial_fraction=.9,ss=False)
