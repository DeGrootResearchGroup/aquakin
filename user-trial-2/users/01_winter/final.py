"""Final design run: python final.py  (about 5 min)."""
import warnings; warnings.filterwarnings("ignore")
from plant_lib import *
from aquakin.plant import oxygen_saturation as osat
Van, Vaer, SRT = 5000.0, 15000.0, 20.0
BAD = dict(muA=0.64, bA=0.15)
def otr(p, r, T):
    cs = 9.09*float(osat(T+273.15)/osat(293.15)); n = p.n_aer
    return [v*1.024**(T-20)*(cs-d)*Vaer/n/1000 for v, d in zip(r["sig"].values(), r["DO"])]
def run(name, T, **kw):
    kw = {"srt_target": SRT, **kw}
    p, s, sol, r = design_case(Van, Vaer, T=T, **kw)
    o = otr(p, r, T)
    print(f"{name:34s}|NH4 {r['SNH']:.2f} NO3 {r['SNO']:.1f} TN {r['TN_tot']:.1f} alk {r['ALK']:.0f} TSSe {r['TSSe_tot']:.0f} | MLSS model {r['MLSS']:.0f} total {r['MLSS_tot']:.0f} |"
          f" WAS model {r['WAS']:.0f} total {r['WAS_tot']:.0f} Qw {r['Qw']:.0f} SRT {r['SRT']:.1f} | O2 {sum(o):.0f} {[round(x) for x in o]} conv {r['conv']}", flush=True)
    return p, s, sol, r, sum(o)
if __name__ == "__main__":
    p9, s9, sol9, r9, o9 = run("9C design", 9.0)
    Qw = r9["Qw"]
    ps, *_ = run("21C same volumes and wastage", 21.0, was=Qw)
    run("21C SRT 10 d", 21.0, srt_target=10.0)
    run("9C, 3 aerobic compartments", 9.0, n_aer=3)
    run("21C, 3 aerobic compartments", 21.0, n_aer=3, was=Qw)
    run("9C +20% load", 9.0, Q=17400.0, was=Qw*1.0)
    run("9C slow nitrifiers", 9.0, over=BAD)
    run("9C slow nitrifiers, 3 comp", 9.0, over=BAD, n_aer=3)
    run("9C slow nitr, 3 comp, SRT 25", 9.0, over=BAD, n_aer=3, srt_target=25.0)
    run("9C low alk 180", 9.0, lab={**LAB, "alkalinity": 180.0})
    run("9C weak denit (etag .4 kh 1.5)", 9.0, over=dict(etag=0.4, kh=1.5))
    try:
        run("9C, Takacs settler 1000 m2", 9.0, takacs=1000.0, was=Qw)
        run("9C, Takacs settler 1000 m2, +20%", 9.0, takacs=1000.0, was=Qw, Q=17400.0)
    except Exception as e:
        print("Takacs", repr(e)[:400])
    # independent oxygen check from N and COD leaving in the streams (9 C), kg/d
    f = {}
    for nm in ("effluent", "wastage"):
        x = p9.stream(sol9, nm); f[nm] = {k: float(v)*float(x.Q[0])/1000 for k, v in zip(model.species, x.C[0])}
    tot = lambda *ks: sum(f[n][k] for n in f for k in ks)
    cod = tot("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"); no3 = tot("SNO")
    nout = no3 + tot("SNH", "SND", "XND") + 0.086*tot("XB_H", "XB_A") + 0.06*tot("XI", "XP")
    n2 = 14.5*48 - nout
    print("O2 by hand: COD oxidized %.0f + 4.57 x %.0f nitrified - 2.86 x %.0f denitrified + DO out = %.0f; kLa route %.0f"
          % (14.5*520-cod, n2+no3, n2, 14.5*520-cod+4.57*(n2+no3)-2.86*n2+tot("SO"), o9))
