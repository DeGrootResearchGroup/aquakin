exec(open("2197/a.py").read().split('if __name__')[0])
import traceback
K={"loss":"nll","sigma":"estimate"}
for nz in (0.,.01):
  fit(f"issue, estimate, noise {nz}",{"s.a":.75,"s.b":.1},noise=nz,**K)
  for tr in ("positive_log","logit"): fit(f"only a measured, a .8, {tr}, estimate, noise {nz}",{"s.a":.8,"s.b":.1},noise=nz,obs_ports=["sta"],transforms={"s.a":tr,"s.b":tr},**K)
  fit(f"b>=.3, estimate, noise {nz}",{"s.a":.75,"s.b":.1},noise=nz,start=(.3,.35),bounds={"s.a":(0.,1.),"s.b":(.3,1.)},**K)
p=mk(); 
import aquakin.plant.calibrate as c
y0=jnp.zeros(p.initial_state().shape); D=np.asarray(p.solve((0.,10.),t_eval=T,params=p.parameter_values({"s.a":.75,"s.b":.1}),y0=y0).C_named("sta","A"))
D=np.stack([D,np.asarray(p.solve((0.,10.),t_eval=T,params=p.parameter_values({"s.a":.75,"s.b":.1}),y0=y0).C_named("stb","A"))],1)+.01*np.random.default_rng(0).normal(size=(6,2))
try: p.calibrate(D,T,["s.a","s.b"],t_span=(0.,10.),y0=y0,observables=[("sta.out","A"),("stb.out","A")],optimizer=aquakin.OptimizerConfig(bounds={"s.a":(0.,1.),"s.b":(.3,1.)}),**K)
except Exception: print("".join(traceback.format_exc().splitlines(True)[-24:]))
