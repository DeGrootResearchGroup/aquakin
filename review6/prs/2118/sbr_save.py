from sbr_mk import *
import pickle,sys
print(aquakin.__file__)
p=plant(); T=6*PER; pts=[T+.5*(CUM[i]+CUM[i+1]) for i in range(8)]+[T+CUM[3]-1e-6,T+CUM[4]-1e-6,T+CUM[6]-1e-6]
sol=p.solve((0,T+PER),t_eval=jnp.asarray(sorted(pts)),rtol=1e-8,atol=1e-7)
pickle.dump([(t,{u:{k:float(v) for k,v in d.items()} for u,d in p.named_state(sol.state[i]).items()}) for i,t in enumerate(sorted(pts))],open(f"2118/sbr_{sys.argv[1]}.pkl","wb"))
sol2=p.solve((0,3*PER),t_eval=jnp.linspace(0,3*PER,301))
for ext in ("",): 
    try: sol2.save(f"2118/sol_{sys.argv[1]}.npz"); print("saved")
    except Exception as e: print("save",type(e).__name__,e)
try: p.to_spec(f"2118/spec_{sys.argv[1]}.yaml"); print("spec")
except Exception as e: print("spec",e)
