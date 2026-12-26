"""Usual on/off law: aerate while A is BELOW sp ('0.05*step(sp-[A])'), so the solution slides along A=sp.
RIGHT (Filippov): V=100,Q=10,A_in=1,k=.1: off: A -> .5; on: (0.1+0.2)/0.25=1.2. sp=0.9 lies between -> A stays 0.9
for ever: dA/dk=0, dA/dA_in=0, dA/dsp=1; mean kLa = (.2*.9-.1)/(4-.9)=.0258.
Also the one-way case: the DO-like start above sp (3) falling: same slide after arrival.
second: pump law 'Q off while ..'. FD of the solve with 3 step sizes as a second route."""
import sys,os,time; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml'); K="simple_decay.A_to_B.k"
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="A",kla_signal="k",do_sat=4.)))
p.add_unit(ExpressionController("c",model=m,signal_name="k",law="0.05*step(sp-[A])",constants={"sp":.9})); p.connect("t.out","c.measured")
p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in")
for A0 in (3.,.2):
    y0=p.initial_state().at[0].set(A0); f=lambda s:s.state[-1:,0]
    for rt in (None,1e-9):
        kw={} if rt is None else dict(rtol=rt)
        t=time.time()
        try:
            s=p.solve((0.,30.),t_eval=jnp.asarray([0,10.,20.,30.]),y0=y0,**kw); print("A0",A0,"rtol",rt,"A",np.asarray(s.state[:,0]),"RIGHT .9 at the end; s:",round(time.time()-t,1),flush=True)
        except Exception as e: print("A0",A0,rt,"solve RAISED",type(e).__name__,str(e)[:200],round(time.time()-t,1),flush=True)
    i=p.parameter_index(K); q=p.default_parameters()
    for h in(1e-2,1e-3):
        try: print("  FD",h,(float(p.solve((0.,30.),params=q.at[i].add(h),y0=y0).state[-1,0])-float(p.solve((0.,30.),params=q.at[i].add(-h),y0=y0).state[-1,0]))/2/h)
        except Exception as e: print("  FD raised",type(e).__name__)
    for md in("forward","reverse"):
        try: print("  dA/dk RIGHT 0 GOT",md,np.asarray(p.dynamic_sensitivity(output_fn=f,t_span=(0.,30.),wrt=[K],mode=md,y0=y0)),flush=True)
        except Exception as e: print("  ",md,"RAISED",type(e).__name__,str(e)[:200],flush=True)
