from lib import *
from b11lim import LIM
@probe
def lim():
    f=P("work/ext/lim.yaml"); f.write_text(LIM); print(LIM[:600])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=aquakin.load_model_from_file(f); print([str(x.message)[:200] for x in w], m.positivity_threshold)
@probe
def bod():
    from aquakin.plant.measures import measure_map
    print(measure_map(aquakin.load_model("asm1"),["BOD"]).W.ravel())
@probe
def vfa_adm1():
    "default data units of own channel on adm1"
    pass
@probe
def evaluate_units_kg():
    "kg/m3 model: limits & means with COD unit; A in kgCOD/m3 particulate"
    M=DECAY.replace("description: a, units: g/m3","description: a, units: kgCOD/m3").replace("description: b, units: g/m3","description: b, units: g_COD/m3").replace("{A: -1, B: 1}","{A: -1, B: 1000}")
    d=project("kg","Q: 100.0, composition: {A: 0.03}",model=M)
    s=study(d,"f","kind: scenarios\nscenarios: {a: {}}\nstreams: [effluent]\nobservables: [{stream: effluent, channels: [COD, A, B, 'x = [A] + 0.001*[B]']}]\nchannels: [COD, A]\nlimits: [{stream: effluent, channel: COD, max: 29},{stream: effluent, channel: A, max: 0.02}]"); run_study(s); print(read_table(s/"results/comparison.csv")); print((s/"results/scenarios/a/measured.yaml").read_text()); print(yaml.safe_load((s/"results/scenarios.yaml").read_text())["units"])
@probe
def mixed_sum():
    "own channel mixing kg and g species: refused?"
    d=P("work/kg"); s=study(d,"g","kind: simulate\nobservables: [{stream: effluent, channels: ['x = [A] + [B]']}]"); run_study(s); print((s/"results/measured.yaml").read_text())
