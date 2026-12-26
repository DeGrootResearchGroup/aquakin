from common import *
import tempfile
m=fx("simple_model")
def model(k,unit="s-1"):
    t=open(FX+"simple_model.yaml").read().replace("value: 0.1",f"value: {k}").replace('"s-1"',f'"{unit}"').replace("bounds: [1.0e-3, 10.0]","bounds: null").replace("        bounds: null\n","")
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(t); f.close()
    return aquakin.load_model_from_file(f.name)
C0=jnp.array([1.0,0.0])
print("--- boolean, quiet")
r=BatchReactor(m,m.default_conditions())
for name,c in (("bool",lambda t,y,p:t>5.0),("float",lambda t,y,p:t-5.0)):
    s=r.solve(C0,(0.,200.),jnp.array([5.,20.,200.]),events=[Event(cond_fn=c,direction=0 if name=="bool" else 1,terminal=True,name="e")])
    print(name,s.events_log,s.C[-1])
print("--- double crossing inside one step")
# B peak via t-based hump: cond = 1-(t-50)^2 , up at 49, down at 51 on a quiet solve
for d in (1,-1,0):
    s=r.solve(C0,(0.,1000.),events=[Event(cond_fn=lambda t,y,p:1-(t-500.)**2,direction=d,name="e")])
    print(d,s.events_log)
print("--- time scale invariance")
for scale in (1,1e3,1e6,1e8,1e9,1e10):
    mm=model(0.1*scale); rr=BatchReactor(mm,mm.default_conditions(),settings=SolverSettings(rtol=1e-9))
    te=np.array([0.,5,10,10.001,20])/scale
    s=rr.solve(C0,(0.,20/scale),te,events=[Event(at_times=[0.5/scale,10/scale],apply=lambda t,y,p:y.at[0].add(1.0),name="d")])
    s2=rr.solve(C0,(0.,20/scale),te)
    print(f"{scale:g}",s.C[:,0],[(t*scale) for t,_ in s.events_log],s2.C[:,0])
    s=rr.solve(C0,(0.,20/scale),te,events=[Event(cond_fn=lambda t,y,p:y[0]-0.5,direction=-1,apply=lambda t,y,p:y.at[0].add(1.0),name="d")])
    print("   state",s.C[:,0],[(t*scale) for t,_ in s.events_log])
