"""Searches of window1 started in poor designs."""
import warnings,aquakin,numpy as np,ref,time,sys
warnings.simplefilter("ignore"); print(aquakin.__file__)
m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/examples/ozone_demand.yaml"); r=aquakin.BatchReactor(m,m.default_conditions())
L=[("7.27",[0,10,484.86,494.86,504.86,514.86],36.2),("12.48",[.7,502.8,512.8,522.8,532.8,7200.],150.),("7.03",[0,10,20,489.3,499.3,509.3],35.1),("1.97",[10.6,20.6,519.9,529.9,539.9,549.9],150.),("two at the end",[.7,500,510,520,7190,7200.],150.),("three at the end",[.7,500,510,7180,7190,7200.],150.),("late pair",[0,10,3000,3010,7190,7200.],50.),("all but one late",[.7,7160,7170,7180,7190,7200.],150.),("all in the first minute",[0,10,20,30,40,50.],50.)]
for n,t,d in L:
    q0=time.time()
    try:
        q=aquakin.optimize_experiment(r,aquakin.Experiment(m.concentrations({"O3":d,"D":15.,"M":1000.}),np.array(t,float),sigma=1.,observed_species=["O3"]),["fast.k1","slow.k2"],time_bounds=(0.,7200.),min_spacing=10.,initial_bounds={"O3":(20.,150.)})
        x=q.experiments[0]; print(f"{n:24s} {q.initial_value:.4f} -> {q.value:.4f} success {q.success} dose {float(x.C0[0]):.1f} {np.round(x.t_obs,1).tolist()} {time.time()-q0:.0f}s",flush=True)
    except Exception as e: print(n,type(e).__name__,str(e)[:150])
