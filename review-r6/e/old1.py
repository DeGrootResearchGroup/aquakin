# run under 0.6.0
import sys; sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/e/old")
import aquakin, shutil, pathlib, numpy as np
print(aquakin.__file__, aquakin.__version__)
from aquakin.study import *
import aquakin.study as st
from aquakin.study import run_study, freeze_study, new_project, study_results
W=pathlib.Path("/tmp/claude-0/s/454775769116/scratchpad/e/work/up"); shutil.rmtree(W,ignore_errors=True); W.mkdir(parents=True)
new_project(W/"b1","bsm1")
b=W/"b1/studies"
run_study(b/"steady")
def mk(n,t):
    (b/n).mkdir(); (b/n/"study.yaml").write_text(t); return b/n
s=mk("frozen","study:\n  kind: simulate\n  streams: [effluent]\n  initial_state: steady\n  time: {t_span: [0, 2], t_eval: {start: 0, stop: 2, num: 9}}\n")
freeze_study(s); run_study(s)
s=mk("live","study:\n  kind: simulate\n  streams: [effluent]\n  initial_state: steady\n  time: {t_span: [0, 2], t_eval: {start: 0, stop: 2, num: 9}}\n")
run_study(s)
for n in ("steady","frozen","live"):
    r=study_results(b/n); print(n, {k:(v.get("effluent",{}).get("SNH") if isinstance(v,dict) and "effluent" in v else None) for k,v in r.items()})
from aquakin.study import read_results
print(read_results(b/"frozen","streams",columns=["effluent.SNH"],stats=True)["stats"])
