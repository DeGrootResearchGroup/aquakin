from lib import *
@probe
def stale_chain():
    "edit base of extends -> stale; edit scenario table -> stale"
    d=project("st","Q: 100.0, composition: {A: 30.0}",flow=FLOW.replace("decay: {source: models/decay.yaml}","v: {source: models/v.yaml}").replace("model: decay","model: v")); (d/"models/v.yaml").write_text("model: {name: v, extends: ./decay.yaml}\n")
    s=study(d,"sc","kind: scenarios\nscenarios: {a: {}, b: {influents: {feed: x.csv}}}\nstreams: [effluent]\ntime: {t_span: [0, 5], t_eval: [0,1,5]}",x="t,Q,A\n0,100,60\n10,100,60\n"); run_study(s); print(check_study(s).state)
    (s/"x.csv").write_text("t,Q,A\n0,100,90\n10,100,60\n"); r=check_study(s); print(r.state,r.reasons); (s/"x.csv").write_text("t,Q,A\n0,100,60\n10,100,60\n")
    (d/"models/decay.yaml").write_text(DECAY.replace("value: 2.0","value: 3.0")); r=check_study(s); print(r.state,r.reasons)
@probe
def rename_ext_units():
    "variant overrides units of a species only: g/m3 -> kg/m3; stoich unchanged => warn?"
    (P("work/ext")/"q.yaml").write_text("model: {name: q, extends: asm1}\nspecies:\n  - {name: XB_H, units: kg_COD/m3}\n"); m=aquakin.load_model_from_file("work/ext/q.yaml"); print(m.species_units["XB_H"], len(m.check_units()), m.default_concentrations()[m.species_index["XB_H"]], len(m.check_conservation()))
@probe
def tkn_new_species():
    "extends asm1 with organic nitrite species, NOx/TKN/TN by hand: SNO2=5 SNO=3 SNH=2 -> NOx 8 TKN 2+... "
    (P("work/ext")/"n.yaml").write_text("model: {name: n, extends: asm1}\nspecies:\n  - {name: SNO2, description: nitrite, units: g_N/m3, default_concentration: 0, composition: {COD: -3.43, N: 1}, nitrogen_form: oxidized}\n  - {name: SN2O, description: n2o, units: g_N/m3, default_concentration: 0, composition: {COD: -2.29, N: 1}, nitrogen_form: gas}\nreactions:\n  - {name: r, rate: 'kx*[SNO2]', parameters: {kx: {value: 1, units: 1/d}}, stoichiometry: {SNO2: -1, SN2O: 1}}\n")
    m=aquakin.load_model_from_file("work/ext/n.yaml"); from aquakin.plant.measures import measure_map
    W=measure_map(m,["TKN","NOx","TN","COD"]).W; C=np.asarray(m.concentrations({"SNO2":5.,"SNO":3.,"SNH":2.,"SN2O":7.,"SS":10.,**{s:0. for s in m.species if s not in("SNO2","SNO","SNH","SN2O","SS")}})); print(C@np.asarray(W))
@probe
def influent_csv_header():
    from aquakin.plant import read_influent_csv
    m=aquakin.load_model("asm1")
    f=P("work/ext/i.csv"); f.write_text("t [h],Q [m3/h],T [degC],SNH [mg/L],SS [kg/m3]\n0,10,15,30,0.1\n24,20,16,40,0.2\n"); s=read_influent_csv(f,m); print(s.t,s.Q,s.T,s.C[:,m.species_index["SNH"]],s.C[:,m.species_index["SS"]])
    s.to_csv if hasattr(s,"to_csv") else None
@probe
def sweep_step_dup():
    "saved stats with an influent step: flow-weighted mean by hand; Q 100->300 at t=5; feed A 30->90"
    d=project("ss","Q: '100+200*step(t-5)', composition: {A: '30+60*step(t-5)'}"); s=study(d,"m","kind: simulate\nstreams: [effluent]\ninitial_state: steady\ntime: {t_span: [0, 10], t_eval: {start: 0, stop: 10, num: 2001}}"); run_study(s)
    r=read_results(s,"streams",stats=True)["stats"]; print({k:(v["time_mean"],v.get("flow_weighted_mean"),v.get("mean_load"),v.get("load")) for k,v in r.items() if k in("feed.A","feed.Q","effluent.A")}, list(r["feed.A"])); print("expect feed.A tm 60, fw (30*100+90*300)/400=75, load 15 kg/d")
