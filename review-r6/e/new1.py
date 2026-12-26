from lib import *
b=P("/tmp/claude-0/s/454775769116/scratchpad/e/work/up/b1/studies")
@probe
def status():
    for n in ("steady","frozen","live"):
        s=check_study(b/n); print(n,s.state,str(s)[:700])
@probe
def read_old():
    for n in ("frozen","live"): print(n,read_results(b/n,"streams",columns=["effluent.SNH"],stats=True)["stats"])
@probe
def rebuild_frozen():
    r=read_results(b/"frozen","stream:ras",columns=["ras.SNH"]) ; print(str(r)[:300])
@probe
def rerun_frozen():
    run_study(b/"frozen",replace=True); print(read_results(b/"frozen","streams",columns=["effluent.SNH"],stats=True)["stats"])
@probe
def rerun_live():
    run_study(b/"live",replace=True); print(read_results(b/"live","streams",columns=["effluent.SNH"],stats=True)["stats"])
@probe
def rerun_steady():
    run_study(b/"steady",replace=True); print({k:v.get("SNH") for k,v in study_results(b/"steady")["streams"].items()})
