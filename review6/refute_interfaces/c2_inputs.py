"""Which everyday inputs are hit, four asm1 tanks (52 states). For each: gradient of SNH in tank 4 at 8 d, default (coloured)
against colored_jacobian=False (checked against scipy in c1) and forward mode. usage: c2_inputs.py case..."""
import sys, warnings, aquakin, jax, numpy as np, jax.numpy as jnp
from aquakin import IntegratorConfig
from aquakin.plant import InfluentExpression
a=aquakin.load_model("asm1")
F0=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.); HI={**F0,"SS":150.,"SNH":50.,"XS":350.}
c=lambda F:[F.get(s,0.) for s in a.species]
def series(t,fr,Q=None): return aquakin.InfluentSeries(t=np.array(t,float),Q=np.full(len(t),1000.) if Q is None else np.array(Q,float),C=np.array([(1-x)*np.array(c(F0))+x*np.array(c(HI)) for x in fr]),model=a)
W="step(t-5)"
def expr(q,comp): return InfluentExpression(a,Q=q,composition={**{k:v for k,v in F0.items()},**comp})
CASES={
 "ramp5": lambda:(series([0,5,6,60],[0,0,1,1]),{}),
 "flow_ramp5": lambda:(series([0,5,6,60],[0,0,0,0],[1000,1000,2000,2000]),{}),
 "snh_ramp5": lambda:(aquakin.InfluentSeries(t=np.array([0,5,6,60.]),Q=np.full(4,1000.),C=np.array([c(F0),c(F0),c({**F0,"SNH":50.}),c({**F0,"SNH":50.})]),model=a),{}),
 "record15min_step5": lambda:(series([0,5,5+1/96,60],[0,0,1,1]),{}),
 "daily_samples_first_two_equal": lambda:(series(range(9),[0,0,.3,.9,.2,.7,1,.5,.1],[1000,1000,1200,1500,900,1100,1300,1000,1000]),{}),
 "daily_samples": lambda:(series(range(9),[0,.2,.3,.9,.2,.7,1,.5,.1],[1000,1100,1200,1500,900,1100,1300,1000,1000]),{}),
 "diurnal_expr": lambda:(expr("1000 + 200*sin(2*pi*t)",{"SNH":"31.6 + 8*sin(2*pi*t - 0.5)"}),{}),
 "step_expr": lambda:(expr("1000 + 500*step(t-5)",{"SNH":"31.6 + 18*step(t-5)"}),{}),
 "smooth_expr": lambda:(expr("1000 + 1000/(1+exp(-(t-5)/0.1))",{"SNH":"31.6 + 18/(1+exp(-(t-5)/0.1))"}),{}),
 "storm_pulse_expr": lambda:(expr("1000 + 1000*max(0, sin(2*pi*(t-5)))*step(t-5)*step(6-t)",{}),{}),
 "kla_step": lambda:(series([0,60],[0,0]),dict(kla="120 - 80*step(t-5)")),
 "kla_smooth": lambda:(series([0,60],[0,0]),dict(kla="120 - 100/(1+exp(-(t-5)/0.1))")),
}
def build(case):
    inf,o=CASES[case](); p=aquakin.Plant("p",time_unit="d")
    for i in range(4): p.add_unit(aquakin.CSTRUnit(f"t{i}",a,volume=300.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=o.get("kla",120.))))
    p.add_influent("f",inf,to="t0.in")
    for i in range(3): p.connect(f"t{i}",f"t{i+1}")
    return p
if __name__=="__main__":
    print(aquakin.__file__)
    for case in sys.argv[1:] or CASES:
        try:
            p=build(case); v0=p.default_parameters(); T=8.; names=p.parameter_names()
            def f(v,**k):
                z=p.solve(t_span=(0,T),t_eval=jnp.asarray([T]),params=v,rtol=1e-8,**k); return p._split_state(z.state[-1])["t3"][a.species_index["SNH"]]
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always"); g=np.asarray(jax.grad(f)(v0))
            d=np.asarray(jax.grad(lambda v:f(v,integrator=IntegratorConfig(colored_jacobian=False)))(v0))
            y=float(f(v0)); eg,ed=g*np.asarray(v0)/y,d*np.asarray(v0)/y; big=np.abs(ed)>.02*np.abs(ed).max()
            r=np.where(big,np.abs(g/np.where(d==0,1,d)-1),0); j=int(np.argmax(r)); i=p.parameter_index("asm1.muA")
            rf=p._colored._adjoint_builder[4]; pat=np.asarray(rf.pattern)!=0; col=np.asarray(rf.color_of)
            print(f"{case:32s} dmuA GOT {g[i]:.5g} RIGHT {d[i]:.5g} ({100*(g[i]/d[i]-1):+.3g}%)  worst material {names[j]} {g[j]:.5g} vs {d[j]:.5g} ({100*r[j]:.3g}%)  time-col entries {int(pat[:-1,-1].sum())} colours {rf.seed.shape[1] if hasattr(rf,'seed') else col.max()+1} warn {len([1 for x in w if 'olor' in str(x.message)])}",flush=True)
        except Exception as e: print(case,type(e).__name__,str(e)[:300].replace(chr(10)," "),flush=True)
