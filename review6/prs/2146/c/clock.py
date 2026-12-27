"""One physical plant (storage tank, then an asm1 tank) on four clocks. In time against scipy for the level (own rule, days), steady by both solvers."""
import sys,warnings; warnings.simplefilter("ignore")
import aquakin,jax.numpy as jnp,numpy as np; from aquakin import *; from aquakin.plant import *
from scipy.integrate import solve_ivp
print(aquakin.__file__.split("/")[-3]); a=aquakin.load_model("asm1"); K={"d":1.,"h":24.,"min":1440.,"s":86400.}
F=dict(SI=30.,SS=69.5,XI=51.,XS=202.,XB_H=28.,XB_A=1.,SNH=31.6,SND=7.,XND=10.6,SALK=7.)
def plant(c,V,out=None,Q=(200.,200.),f0=.5,heat=False,level=None,ramp=(.5,1.)):
    k=K[c]; p=Plant("p",time_unit=c); kw=dict(output_flow=out/k) if level is None else dict(level_setpoint=level[0],level_gain=level[1]/k,output_flow_bias=level[2]/k)
    p.add_unit(StorageTank("st",a,volume=V,initial_fraction=f0,**kw)); C=np.array([[F.get(s,0) for s in a.species]]*4); T=np.array([283.15,283.15,293.15,293.15]) if heat else None
    p.add_influent("f",InfluentSeries(t=np.array([0,ramp[0],ramp[1],1e3]),Q=np.array([Q[0],Q[0],Q[1],Q[1]]),C=C,model=a,T=T),to="st.in")
    p.add_unit(MixerUnit("m",["o","b"],a)); p.connect("st.out","m.o"); p.connect("st.bypass","m.b"); p.add_unit(CSTRUnit("t",a,volume=300.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100./k))); p.connect("m","t")
    if heat: p.set_temperature_model(HeatBalanceTemperature())
    return p
def rule(V,Vm,Q,req):   # flows per day, from the docstring: feed turns to bypass over the last 1 % below 90 %, release ramps to the feed over 1 % below 10 %
    b=.01*Vm; full=.9*Vm; cut=max(.1*Vm-b,b); r=np.clip((V-cut)/b,-1,1); d=req(V); rel=max(r*d+(1-r)*min(d,Q),0); s=Q-req(full); room=min((full-V)/b,1.) if s>0 else 1.
    return room*(Q-rel) if room>0 else room*s
CS={"fills":dict(V=300.,out=100.,Q=(200.,350.)),"empties":dict(V=300.,out=400.,Q=(200.,150.)),"starts over full":dict(V=300.,out=100.,f0=.98),"starts near empty":dict(V=300.,out=150.,Q=(200.,140.),f0=.02),"level":dict(V=500.,level=(200.,4.,200.),Q=(200.,500.)),"level reaches full":dict(V=250.,level=(200.,2.,200.),Q=(200.,500.)),"in balance":dict(V=300.,out=200.),"fills, heat":dict(V=300.,out=100.,Q=(200.,350.),heat=True)}
for n,kw in CS.items():
    ref=None; print("==",n)
    req=(lambda V:kw["out"]) if "out" in kw else (lambda V:max(kw["level"][2]+kw["level"][1]*(V-kw["level"][0]),0)); q=kw.get("Q",(200.,200.)); Qf=lambda t:np.interp(t,[0,.5,1.,1e3],[q[0],q[0],q[1],q[1]])
    te=np.array([.7,1.2,3.]); own=solve_ivp(lambda t,y:[rule(y[0],kw["V"],Qf(t),req)],(0,3.),[kw.get("f0",.5)*kw["V"]],method="Radau",rtol=1e-10,atol=1e-9,t_eval=te,max_step=.01).y[0]
    for c in K:
        try:
            p=plant(c,**kw); s=p.solve((0,3.*K[c]),jnp.asarray(te*K[c]),rtol=1e-7); x=np.asarray(s.state); V=x[:,p._state_layout["st"][0]+a.n_species]
            ys=[]
            for f in ("steady_state","run_to_steady_state"):
                try: z=getattr(p,f)(); ys.append((np.asarray(z.state),bool(z.converged)))
                except Exception as e: ys.append((np.full(x.shape[1],np.nan),type(e).__name__))
            if ref is None: ref=(x,[y[0] for y in ys])
            d=lambda A,B:np.nanmax(np.abs(A-B)/(np.abs(B)+1e-2)); i=p._state_layout["st"][0]+a.n_species; bal=p.mass_balance(s) if 0 else None
            print(f"  {c:4s} level {np.round(V,4)} own {np.round(own,4)} | all states against days {d(x,ref[0]):.1e} | steady level {ys[0][0][i]:.4f} {ys[0][1]} long run {ys[1][0][i]:.4f} {ys[1][1]} | steady states against days {d(ys[0][0],ref[1][0]):.1e} {d(ys[1][0],ref[1][1]):.1e}, steady against long run {d(ys[0][0],ys[1][0]):.1e}",flush=True)
        except Exception as e: print("  ",c,type(e).__name__,str(e)[:200].replace("\n"," "),flush=True)
