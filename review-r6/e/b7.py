from lib import *
W=P("/tmp/claude-0/s/454775769116/scratchpad/e/work/ext"); shutil.rmtree(W,ignore_errors=True); W.mkdir(parents=True)
(W/"base.yaml").write_text(DECAY)
def L(n,t,**k): (W/n).write_text(t); return aquakin.load_model_from_file(W/n,**k)
def r(m,T=293.15,**c): 
    return np.asarray(m.dCdt(m.concentrations(c), m.default_parameters(), m.default_conditions().with_(T=T).fields, 0))
@probe
def local_param():
    "derived gives model-level k=5 over a reaction-local k=2; dA/dt at A=1"
    m=L("a.yaml","model: {name: a, extends: ./base.yaml}\nparameters:\n  k: {value: 5.0, units: 1/d}\n"); print(m.parameters, r(m,A=1.0))
@probe
def local_param_shipped():
    m=L("a2.yaml","model: {name: a2, extends: ozone_bromate}\nparameters:\n  k1: {value: 5.0}\n"); print(m.parameters[:4])
@probe
def ovr_local():
    m=L("b.yaml","model: {name: b, extends: ./base.yaml}\nreactions:\n  - {name: dec, parameters: {k: {value: 5.0}}}\n"); print(m.parameters, r(m,A=1.0), r(m,A=1.0,T=283.15), 5*1.1**-10)
@probe
def tscale_kC():
    "derived in degC: both condition and ref_T restated"
    m=L("c.yaml","model: {name: c, extends: ./base.yaml}\nconditions: [{name: T, units: degC, default: 20}]\nreactions:\n  - {name: dec, parameters: {k: {temperature: {ref_T: 20}}}}\n"); print(r(m,A=1.0,T=10.0))
@probe
def limiter_thr():
    "limiter thresholds in extends; A in kg/m3 threshold 1e-3 vs own 1e-6. at A=5e-4: factor .5 shared"
    m=L("d.yaml","model: {name: d, extends: ./base.yaml}\npositivity_limiter: {threshold: 1.0e-3}\n"); print(r(m,A=5e-4)/1e-3)
    m=L("e.yaml","model: {name: e, extends: ./d.yaml}\npositivity_limiter: {thresholds: {A: 1.0e-4}}\n"); print(r(m,A=5e-4)/1e-3)
    m=L("f.yaml","model: {name: f, extends: ./e.yaml}\npositivity_limiter: {threshold: 1.0e-2}\n"); print(r(m,A=5e-4)/1e-3)
    m=L("g.yaml","model: {name: g, extends: ./e.yaml}\npositivity_limiter: null\n"); print(r(m,A=5e-4)/1e-3)
@probe
def limiter_units_change():
    "asm2d alkalinity units"
    for n in ("asm2d","asm2d_chemp","wats_sewer","asm2d_tud"):
        m=aquakin.load_model(n); print(n,m.positivity_threshold,m.positivity_thresholds,m.positivity_excluded)
@probe
def remove_species_param():
    m=L("h.yaml","model: {name: h, extends: ./e.yaml}\nremove: {species: [A]}\n"); print(m.species,m.positivity_thresholds)
@probe
def petersen_nested():
    m=aquakin.load_model("asm1",parameter_set="petersen_2002_zele"); x=m.petersen_matrix(); print(type(x),[a for a in dir(x) if a[0]!="_"]); print(x.to_markdown()[:1500])
    y=m.petersen_matrix(params=m.default_parameters().at[m.param_index["Y_H"]].set(0.5)) if True else 0; print(y.to_markdown()[:800])
@probe
def ps_on_derived_species_removed():
    m=L("i.yaml","model: {name: i, extends: asm1}\nremove: {reactions: [ammonification], parameters: [ka]}\n",parameter_set="bsm"); print(m.parameter_set)
@probe
def two_level_set():
    m=L("j.yaml","model: {name: j, extends: asm1_ammonia_limitation}\n",parameter_set="bsm"); print(m.parameter_set.name, r(m,T=288.15).round(3))
