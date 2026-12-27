"""What still slips through, by parameter name; and coupled limits. The splitter fit with both fractions seen."""
src=open("fit.py").read(); exec(src[:src.index('C="clar.capture')])
sys.path.insert(0,os.path.dirname(os.path.dirname(aquakin.__file__)))
from tests.integration.test_operating_parameters import CASES
fx={"simple_model":m,"asm1":a,"adm1":load_model("adm1")}
print("--- parameters that take a negative or absurd value")
for n,c in CASES.items():
    P=None
    for k in ("simple_model","asm1","adm1"):
        try: P=c.build(fx[k]); P.initial_state(); break
        except Exception as e: err=e; P=None
    if P is None: print(n,"not built",type(err).__name__); continue
    out=[]
    for q in P.parameter_names():
        o=q.split(".")[0]
        if o not in P.units: continue
        v=float(P.default_parameters()[P.parameter_index(q)]); ok=[]
        for x in (-abs(v)-1,1000*abs(v)+1):
            try: P.parameter_values({q:x}); ok.append(x)
            except Exception: pass
        if ok: out.append((q,ok))
    print(f"{n:28s}",[f"{q}={[float('%.4g'%x) for x in ok]}" for q,ok in out],flush=True)
print("--- splitter pump negative by name")
P=Plant("p",time_unit="s"); P.add_unit(SetpointSplitter("split",m,{"x":4.},remainder_port="r")); P.add_unit(CSTRUnit("tx",m,50.,["in"],conditions={"T":293.15})); P.add_unit(CSTRUnit("tr",m,80.,["in"],conditions={"T":293.15})); P.connect("split.x","tx.in"); P.connect("split.r","tr.in"); P.add_influent("feed",InfluentSeries.constant(m,{"A":2.,"B":.5},Q=10.),to="split")
for x in (-5.,25.):
    def f():
        q=P.parameter_values({"split.x":x}); s=P.solve((0.,20.),t_eval=jnp.linspace(0,20,41),params=q); sx=P.stream(s,"split.x"); sr=P.stream(s,"split.r"); return "Q x",float(sx.Q[-1]),"Q r",float(sr.Q[-1]),"feed 10"
    t(f"split.x = {x}",f)
def fitab(lab,tr,**o):
    P=sp(); q=P.default_parameters(); 
    for n,x in tr.items(): q=q.at[P.parameter_index(n)].set(x)
    y0=P.initial_state()*0+.7
    def f():
        s=P.solve((0.,20.),t_eval=te,params=q,y0=y0,rtol=1e-8); obs=jnp.stack([P.stream(s,k).C_named("A") for k in("ta.out","tb.out")],1)
        r=P.calibrate(obs,te,["split.a","split.b"],observables=[("ta.out",["A"]),("tb.out",["A"])],t_span=(0.,20.),y0=y0,optimizer=OptimizerConfig(**o)); return [round(float(r.params[P.parameter_index(n)]),4) for n in tr],list(tr.values()),r.converged,getattr(r,"at_bound",None)
    t(lab,f)
fitab("fit a .75, b .1 from .3,.3 no bounds",{"split.a":.75,"split.b":.1}); fitab("fit a .5, b .2 no bounds",{"split.a":.5,"split.b":.2})
fitab("same, bounds (0,1) each",{"split.a":.5,"split.b":.2},bounds={"split.a":(0.,1.),"split.b":(0.,1.)}); fitab("a .75, bounds (0,1) each",{"split.a":.75,"split.b":.1},bounds={"split.a":(0.,1.),"split.b":(0.,1.)}); fitab("a .75, use_model_bounds=False",{"split.a":.75,"split.b":.1},use_model_bounds=False)
