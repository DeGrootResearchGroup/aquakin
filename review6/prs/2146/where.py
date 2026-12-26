src=open("2146/collapse.py").read().split("for nm,f in")[0]; exec(src)
import re
src2=src[src.index("def sbr"):src.index("def tank")].replace("np.linspace(0,days*k,25)","np.array([0.,.78,.7915,.791583,.7917,.8,.85])*k").replace("def sbr","def at")
exec(src2)
y=at("d",1e-8); print("holding level at t=0,.78,.7915,.791583,.7917,.8,.85:",y[:,-1],"; full band starts at 11.88")
for q in (55.,58.,60.,61.,63.,66.,70.):
    for c in "dh":
        try: sbr(c,1e-10,Q=q); r="ok"
        except Exception as e: r=type(e).__name__+" t~"+str(e).split("t ~ ")[1][:8]
        print("feed",q,c,r,flush=True)
