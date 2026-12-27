"""Charts of a long run: figures stated against numpy on the saved table; time, memory, size."""
import sys,warnings; warnings.simplefilter("ignore"); import aquakin,jax.numpy as jnp,numpy as np,yaml,pathlib,shutil,json,time,re,tracemalloc; from aquakin import *; from aquakin.plant import *; from aquakin.study import *
tag=aquakin.__file__.split("/")[-3]; print("=====",tag); w=pathlib.Path("q_"+tag).absolute(); m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/ef/tests/fixtures/simple_model.yaml"); N=int(sys.argv[1]) if len(sys.argv)>1 else 20001
def tr(l,f):
    t=time.time()
    try: r=f(); print(f"{l} | {r} | {time.time()-t:.2f}s",flush=True); return r
    except Exception as e: print(l,"| RAISED",type(e).__name__,str(e)[:260].replace("\n"," "),flush=True)
def plant(two=False):
    p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit("t",m,volume=.5,input_port_names=["in"],conditions={"T":293.15})); 
    # one short spike, between every n-th row of a thinned table
    t=np.array([0,500.03,500.05,500.10,500.12,1000.3,1000.4,2e4]); c=np.array([1,1,60,60,1,1,1,1.]); p.add_influent("f",InfluentSeries(t=t,Q=np.full(8,100.),C=np.column_stack([c,0*c]),model=m),to="t.in"); p.register_stream("effluent","t.out"); return p
shutil.rmtree(w,ignore_errors=True); w.mkdir(); plant().to_spec(w/"flowsheet.yaml")
def study(n,s): f=w/"studies"/n; f.mkdir(parents=True,exist_ok=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":s})); return f
S=study("long",{"kind":"simulate","time":{"t_span":[0,1000],"t_eval":{"start":0,"stop":1000,"num":N}},"streams":["effluent"]}); tr("run",lambda:run_study(S).state)
T=np.genfromtxt(S/"results/streams.csv",delimiter=",",names=True); nm=[n for n in T.dtype.names if n.endswith("A")][0]; A=T[nm]; print("saved rows",len(A),"max",A.max(),"last",A[-1],"min",A.min(),"above 5:",int((A>5).sum()),"above 5 in every n-th:",int((A[::max(1,len(A)//1000)]>5).sum()))
from aquakin.mcp import charts as MC,projects as MP; from aquakin.study.charts import study_charts,series_chart
from aquakin.core.charts import svg as SV
c=tr("assistant chart",lambda:(lambda r:(r.summary,[len(x) for x in (r.png or r.svg)]))(MC.chart(str(S),streams=["effluent"],channels=["A"],limit=5.)))
tr("editor chart",lambda:(lambda C:([len(x["svg"]) for x in C],[ [min(ys),len(ys)] for ys in [[float(q.split(",")[1]) for q in re.search(r'points="([^"]+)"',x["svg"]).group(1).split()] for x in C]]))(study_charts(S,"effluent",["A"])))
tr("window t",lambda:MC.chart(str(S),streams=["effluent"],channels=["A"],t=[400,600]).summary[-160:])
tracemalloc.start(); study_charts(S,"effluent",["A"]); print("peak python memory of a chart, MB",round(tracemalloc.get_traced_memory()[1]/1e6,1)); tracemalloc.stop()
S2=w/"studies"/"long2"; shutil.copytree(S,S2); tr("compare",lambda:MC.compare([str(S),str(S2)],"effluent","A",limit=5.).summary)
