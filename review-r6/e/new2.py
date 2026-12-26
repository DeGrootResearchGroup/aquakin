from lib import *
b=P("/tmp/claude-0/s/454775769116/scratchpad/e/work/up/b1/studies")
f=b/"frozen/snapshot/models/asm1.yaml"; orig=f.read_text()
@probe
def follow_advice():
    f.write_text(orig.replace("- name: T\n","- name: T\n  units: K\n"))
    print(check_study(b/"frozen"))
    try: print(str(read_results(b/"frozen","stream:ras",columns=["ras.SNH"]))[:300])
    finally: f.write_text(orig)
@probe
def evaluate_frozen_and_live():
    study(b.parent,"ev","kind: evaluate\nsimulation: frozen"); run_study(b/"ev")
@probe
def balance():
    from aquakin.study import study_mass_balance
    study_mass_balance(b/"frozen")
@probe
def chart():
    from aquakin.study import study_charts
    print(len(study_charts(b/"frozen","effluent",["SNH"])))
    print(len(study_charts(b/"frozen","effluent",["TN"])))
@probe
def results(): print(list(study_results(b/"frozen")))
