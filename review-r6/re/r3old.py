import sys; sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/e/old")
import aquakin, shutil, pathlib, yaml
print(aquakin.__file__, aquakin.__version__)
from aquakin.study import run_study, freeze_study, new_project, study_results
W=pathlib.Path(__file__).parent/"w3"; shutil.rmtree(W,ignore_errors=True)
new_project(W,"bsm1"); s=W/"studies/steady"; run_study(s); freeze_study(s)
print(study_results(s)["streams"]["effluent"]["SNH"]); print((s/"snapshot/models/asm1.yaml").read_text()[:0], [f.name for f in (s/"snapshot").rglob("*")])
# a digester-only project on adm1, whose T declared K already
