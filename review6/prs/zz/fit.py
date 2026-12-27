"""Fits of unit settings: bounds as users write them, transforms, methods, starts; same data on both trees. Truth in brackets."""
src=open("ok1.py").read(); exec(src[:src.index("for lab,ae in")])
m=aquakin.load_model_from_file(os.path.dirname(os.path.dirname(aquakin.__file__))+"/tests/fixtures/simple_model.yaml")
te=jnp.linspace(1.,20.,12)
def cl(cap): 
    P=Plant("p",time_unit="s"); P.add_unit(CSTRUnit("tank",m,100.,["in","r"],conditions={"T":293.15},size_parameters=True)); P.add_unit(IdealClarifier("clar",m,underflow_Q=4.,particulate_species=["B"],capture_efficiency=cap)); P.connect("tank.out","clar.inlet"); P.connect("clar.underflow","tank.r"); P.add_influent("feed",InfluentSeries.constant(m,{"A":2.,"B":.5},Q=10.),to="tank.in"); return P
def sp(a_=.3,b=.3):
    P=Plant("p",time_unit="s"); P.add_unit(RatioSplitter("split",m,{"a":a_,"b":b,"c":1-a_-b})); 
    for k,V in (("a",50.),("b",80.),("c",100.)): P.add_unit(CSTRUnit("t"+k,m,V,["in"],conditions={"T":293.15})); P.connect("split."+k,f"t{k}.in")
    P.add_influent("feed",InfluentSeries.constant(m,{"A":2.,"B":.5},Q=10.),to="split"); return P
def aer(k): 
    P=Plant("p",time_unit="s"); P.add_unit(CSTRUnit("tank",m,100.,["in"],conditions={"T":293.15},aeration=Aeration(kla=k,do_sat=3.,species="A"))); P.add_influent("feed",InfluentSeries.constant(m,{"A":2.,"B":.5},Q=10.),to="tank.in"); return P
def go(lab,P,truth,free,target,ch,opt={},**k):
    q=P.default_parameters()
    for n,x in truth.items(): q=q.at[P.parameter_index(n)].set(x)
    y0=P.initial_state()*0+.7; warnings.simplefilter("always")
    def f():
        s=P.solve((0.,20.),t_eval=te,params=q,y0=y0,rtol=1e-8); st=P.stream(s,target); obs=np.stack([np.asarray(st.C_named(c)) for c in ch],1); t0=time.time()
        with warnings.catch_warnings(record=True) as w:
            r=P.calibrate(jnp.asarray(obs),te,free,target=target,observed_channels=ch,t_span=(0.,20.),y0=y0,optimizer=OptimizerConfig(**opt),**k)
        got=[float(r.params[P.parameter_index(n)]) for n in free]; dt=time.time()-t0
        return f"{np.round(got,5).tolist()} [{list(truth.values())}] conv {getattr(r,'converged',getattr(r,'success',None))} at_bound {getattr(r,'at_bound',None)} {dt:.0f}s "+("W:"+str(w[0].message)[:60] if w else "")
    global t
    try: print(f"{lab:62s} {f()}",flush=True)
    except Exception as e: print(f"{lab:62s} {type(e).__name__}: {str(e)[:260]}",flush=True)
C="clar.capture_efficiency"; ov="clar.overflow"
go("capture, no bounds",cl(.7),{C:.9},[C],ov,["B"]); go("capture at the limit (1)",cl(.7),{C:1.},[C],ov,["B"])
go("capture gauss_newton",cl(.7),{C:.9},[C],ov,["B"],dict(method="gauss_newton")); go("capture 5 starts",cl(.7),{C:.9},[C],ov,["B"],dict(n_starts=5))
for b in ((0.,1.),(0,1),(0.,np.inf),(None,1.),(.5,.95),(1e-6,1-1e-6)): go(f"capture bounds {b}",cl(.7),{C:.9},[C],ov,["B"],dict(bounds={C:b}))
go("capture positive_log transform",cl(.7),{C:.9},[C],ov,["B"],transforms={C:"positive_log"}); go("capture positive_log, bounds (0,1)",cl(.7),{C:.9},[C],ov,["B"],dict(bounds={C:(0.,1.)}),transforms={C:"positive_log"}); go("capture logit",cl(.7),{C:.9},[C],ov,["B"],transforms={C:"logit"})
go("capture starting at 1",cl(1.),{C:.9},[C],ov,["B"]); go("capture starting at 1, log",cl(1.),{C:.9},[C],ov,["B"],transforms={C:"positive_log"})
go("capture use_model_bounds=False",cl(.7),{C:.9},[C],ov,["B"],dict(use_model_bounds=False)); go("capture halfwidth",cl(.7),{C:.9},[C],ov,["B"],dict(param_halfwidth=1.))
go("volume, no bounds",cl(.7),{"tank.volume":130.},["tank.volume"],ov,["A"]); go("volume bounds (0,1000)",cl(.7),{"tank.volume":130.},["tank.volume"],ov,["A"],dict(bounds={"tank.volume":(0.,1000.)})); go("volume log",cl(.7),{"tank.volume":130.},["tank.volume"],ov,["A"],transforms={"tank.volume":"positive_log"})
go("underflow bounds (0,1e4)",cl(.7),{"clar.underflow_Q":5.},["clar.underflow_Q"],ov,["B"],dict(bounds={"clar.underflow_Q":(0.,1e4)}))
go("splitter a and b, no bounds",sp(),{"split.a":.5,"split.b":.2},["split.a","split.b"],"tc.out",["A","B"])
go("splitter a and b, bounds (0,1) each",sp(),{"split.a":.5,"split.b":.2},["split.a","split.b"],"ta.out",["A","B"],dict(bounds={"split.a":(0.,1.),"split.b":(0.,1.)}))
go("splitter a alone, no bounds",sp(),{"split.a":.5},["split.a"],"ta.out",["A","B"]); go("splitter a alone 0.65 at b=.3",sp(),{"split.a":.65},["split.a"],"ta.out",["A","B"])
go("splitter a .75 b .1 (needs both to move)",sp(),{"split.a":.75,"split.b":.1},["split.a","split.b"],"ta.out",["A","B"])
go("kla, no bounds",aer(.05),{"tank.kla":.3},["tank.kla"],"tank.out",["A"]); go("kla log",aer(.05),{"tank.kla":.3},["tank.kla"],"tank.out",["A"],transforms={"tank.kla":"positive_log"}); go("kla and do_sat",aer(.05),{"tank.kla":.3,"tank.do_sat":4.},["tank.kla","tank.do_sat"],"tank.out",["A"]); go("kla start 0",aer(0.),{"tank.kla":.3},["tank.kla"],"tank.out",["A"])
go("alpha to 2.5 (kla 0.1)",aer(.1),{"tank.alpha":2.5},["tank.alpha"],"tank.out",["A"]); go("alpha bounds (0,5)",aer(.1),{"tank.alpha":1.5},["tank.alpha"],"tank.out",["A"],dict(bounds={"tank.alpha":(0.,5.)}))
go("kla with laplace",aer(.05),{"tank.kla":.3},["tank.kla"],"tank.out",["A"],laplace=True); go("kla with a prior",aer(.05),{"tank.kla":.3},["tank.kla"],"tank.out",["A"],priors=PriorConfig(mean={"tank.kla":.3},std={"tank.kla":.1}) if "mean" in PriorConfig.__dataclass_fields__ else None)
print(list(PriorConfig.__dataclass_fields__))
