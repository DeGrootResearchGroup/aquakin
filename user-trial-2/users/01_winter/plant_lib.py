"""Dana's pre-denitrification plant on ASM1 (waste from mixed liquor)."""
import warnings, numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import IdealClarifier, SetpointSplitter, TakacsClarifier
LAB = dict(total_cod=520.0, filtered_cod=190.0, tkn=48.0, ammonia=34.0, nox=0.0, alkalinity=240.0)
ISS_IN = 50.0       # g/m3 influent mineral solids, ASSUMED (not measured, not in ASM1)
SNI = 1.0           # g N/m3 soluble unbiodegradable organic N, ASSUMED (not in ASM1)
model = aquakin.load_model("asm1")

def build(Van, Vaer, srt, T, Q=14500.0, Rint=3.0, Rras=1.0, eff_capture=0.9925, n_aer=1, do=2.0, takacs=None, lab=LAB, fractions=None):
    p = aquakin.Plant("works", time_unit="d")
    TK = T + 273.15
    kw = {} if fractions is None else {"fractions": fractions}
    p.add_unit(aquakin.CSTRUnit("anoxic", model, volume=Van, input_port_names=["feed", "ras", "nitrate"], conditions={"T": TK}))
    prev = "anoxic"
    for i in range(n_aer):
        nm = f"aerobic{i+1}"
        p.add_unit(aquakin.CSTRUnit(nm, model, volume=Vaer/n_aer, input_port_names=["in"], conditions={"T": TK},
            aeration=aquakin.Aeration(do_setpoint=do, do_sat=9.09, temperature_correction=True)))
        p.connect(prev, nm); prev = nm
    p.add_unit(SetpointSplitter("split", model, {"nitrate": Rint*Q, "was": (Van+Vaer)/srt}, remainder_port="to_clar"))
    if takacs:
        p.add_unit(TakacsClarifier("clarifier", model, area=takacs, height=4.0, underflow_Q=Rras*Q))
    else:
        p.add_unit(IdealClarifier("clarifier", model, underflow_Q=Rras*Q, capture_efficiency=eff_capture))
    p.add_influent("feed", aquakin.characterize_influent(model, flow=Q, T=TK, **lab, **kw), to="anoxic.feed")
    p.connect(prev, "split"); p.connect("split.to_clar", "clarifier"); p.connect("split.nitrate", "anoxic.nitrate")
    p.connect("clarifier.underflow", "anoxic.ras")
    p.effluent_endpoint = "clarifier.overflow"
    p.register_stream("effluent", "clarifier.overflow"); p.register_stream("wastage", "split.was")
    p.register_stream("internal_recycle", "split.nitrate"); p.register_stream("ras", "clarifier.underflow")
    p.n_aer = n_aer; return p

def params(p, **over):
    return p.parameter_values({f"asm1.{k}": v for k, v in over.items()}) if over else p.default_parameters()

def solve(p, y0=None, par=None):
    par = p.default_parameters() if par is None else par
    seed = model.concentrations({"XB_H": 1500.0, "XB_A": 120.0, "XS": 50.0, "XI": 1000., "XP": 800., "SO": 1.0, "SNO": 6.0, "SNH": 2.0, "SALK": 3.0})
    if y0 is None:
        y0 = p.initial_state(overrides={u: seed for u in p.list_units() if u == "anoxic" or (u.startswith("aerobic") and "_" not in u)})
    s = p.steady_state(params=par, y0=y0)
    sol = aquakin.PlantSolution(t=jnp.zeros(1), state=s.state[None, :], plant=p, params=par)
    return s, sol

def report(p, s, sol, balance=False):
    ev = p.evaluate(sol); n = p.named_state(s.state); r = {"conv": bool(s.converged), "method": s.method}
    for k in ("SNH", "SNO", "SALK", "SND"): r[k] = float(p.stream(sol, "effluent").C_named(k)[0])
    r["ALK"] = r.pop("SALK")*50
    r["TN"] = float(ev.effluent["TN"]["mean"]); r["TSSe"] = float(ev.effluent["TSS"]["mean"])
    m = p.sludge_age(sol); r["SRT"] = m.SRT; r["MLSS"] = m.mlss; r["WAS"] = m.solids_wasted
    r["an_SNO"] = n["anoxic"]["SNO"]
    if balance:
        r["mb"] = p.mass_balance(p.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 5), y0=s.state, params=sol.params))
    sig = p.signals_at(0.0, s.state, params=sol.params)
    r["sig"] = {k: float(v) for k, v in sig.items()}; r["DO"] = [n[f"aerobic{i+1}"]["SO"] for i in range(p.n_aer)]
    return r

def design_case(Van, Vaer, srt_target, T, tsse=12.0, y0=None, over=None, balance=False, Q=14500.0, Rras=1.0, iss=ISS_IN, was=None, **kw):
    """Steady state with effluent TSS (model part) = tsse; Qw set so that total SRT = srt_target, or Qw given."""
    V = Van + Vaer; mlss = 2800.0
    for it in range(4):
        cap = 1 - tsse*(Q)/(mlss*(1+Rras)*Q)
        # SRT = V X / (Qw X + Qe*Xe)  -> Qw
        qw = was if was else V/srt_target - Q*tsse/mlss
        p = build(Van, Vaer, V/qw, T, Q=Q, Rras=Rras, eff_capture=cap, **kw)
        par = params(p, **(over or {}))
        s, sol = solve(p, y0=y0, par=par); y0 = s.state
        m = p.sludge_age(sol).mlss
        if abs(m-mlss) < 3: break
        mlss = m
    r = report(p, s, sol, balance)
    r["Qw"] = qw; Xiss = iss*Q*r["SRT"]/V            # mineral solids leave as the rest do
    r["MLSS_tot"] = r["MLSS"] + Xiss; r["WAS_tot"] = r["WAS"]*r["MLSS_tot"]/r["MLSS"]; r["TSSe_tot"] = r["TSSe"]*r["MLSS_tot"]/r["MLSS"]
    r["TN_tot"] = r["TN"] + SNI
    return p, s, sol, r
