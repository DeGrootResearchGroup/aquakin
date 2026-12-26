"""Teacher's numbers for solution.md: runs the students' plant, the hand formula and an
independent hand-written ASM1 (scipy) as a check. python final.py  -> prints, solution.png"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import exercise as ex

TH = 1.10757
def hand(T, S, O=2.0, T_correct=True, decay=True):
    f = TH ** (T - 20) if T_correct else 1.0
    return 1 / (0.8 * f * S / (1 + S) * O / (0.4 + O) - (0.05 * f if decay else 0))

# ---- independent ASM1, written from the Henze et al. (1987) table, oxygen fixed at 2
SP = ["SI","SS","XI","XS","XB_H","XB_A","XP","SNO","SNH","SND","XND"]
FEED = np.array([ex.SEWAGE.get(s, 0.0) for s in SP])
SOL = np.array([s[0] == "S" for s in SP])
def asm1(srt, T, O=2.0):
    k = lambda v, th: v * th ** (T - 20)
    muH, muA, bH = k(6, 1.05922), k(.8, TH), k(.62, 1.08447)
    bA, ka, kh = k(.05, TH), k(.08, 1.04564), k(3, 1.03714)
    YH, YA, iB, iP, fP = .67, .24, .086, .06, .08
    out = np.where(SOL, ex.FLOW / ex.VOLUME, 1 / srt)
    def f(t, y):
        SI, SS, XI, XS, XH, XA, XP, NO, NH, ND, XND = y
        ae, an = O / (.2 + O), .2 / (.2 + O) * NO / (.5 + NO)
        g1 = muH * SS / (20 + SS) * ae * XH
        g2 = muH * SS / (20 + SS) * an * .8 * XH
        g3 = muA * NH / (1 + NH) * O / (.4 + O) * XA
        d4, d5, am = bH * XH, bA * XA, ka * ND * XH
        h = kh * (XS / XH) / (.03 + XS / XH) * (ae + .4 * an) * XH
        hn = h * XND / XS
        r = np.array([0, -(g1 + g2) / YH + h, 0, (1 - fP) * (d4 + d5) - h, g1 + g2 - d4, g3 - d5,
                      fP * (d4 + d5), -(1 - YH) / (2.86 * YH) * g2 + g3 / YA,
                      -iB * (g1 + g2) - (iB + 1 / YA) * g3 + am, -am + hn, (iB - fP * iP) * (d4 + d5) - hn])
        return ex.FLOW / ex.VOLUME * FEED - out * y + r
    return f
def run(srt, T, y0, days, te=None):
    return solve_ivp(asm1(srt, T), (0, days), y0, method="LSODA", rtol=1e-10, atol=1e-10, t_eval=te)
SEED = np.array([30, 5, 400, 20, 1000, 80, 200, 20, 5, 1, 1.0])

if __name__ == "__main__":
    print("== minimum SRT, effluent ammonia <= 10 | hand S=10 | washout: sim, S there, hand | common mistakes")
    mins = {}
    for T in (10, 15, 20):
        m = mins[T] = ex.minimum_srt(T)
        lo, hi = .8, 20.                                     # washout: nitrate below 0.1 mg N/L
        while hi - lo > 1e-3:
            c = (lo + hi) / 2
            if ex.steady(c, T)[1]["SNO"] > .1: hi = c
            else: lo = c
        Sw = ex.steady(lo - .02, T)[1]["SNH"]
        print(f"{T} C sim {m:.3f} hand {hand(T,10):.3f} | washout {hi:.3f}, S {Sw:.1f}, hand {hand(T,Sw):.3f}"
              f" | S=40 {hand(T,40):.2f}; no T-corr {hand(T,10,T_correct=False):.2f}; no bA {hand(T,10,decay=False):.2f};"
              f" S=2 {hand(T,2):.2f}; O=1 {hand(T,10,O=1):.2f}; S=1 {hand(T,1):.2f}")
        y = run(m, T, SEED, 3000).y[:, -1]
        print("    own ASM1 at that SRT: ammonia %.3f" % y[SP.index("SNH")], "aquakin %.3f" % ex.steady(m, T)[1]["SNH"])

    print("== doubled wastage")
    te = np.linspace(0, 60, 601); curves = {}
    for a, T in [(8, 10), (8, 15), (8, 20), (6, 10), (1.6 * mins[15], 15), (1.6 * mins[20], 20)]:
        t, S, X = ex.after_change(a, a / 2, T); curves[a, T] = (t, S)
        o = run(a / 2, T, run(a, T, SEED, 3000).y[:, -1], 60, te)
        print(f"{T} C {a:.2f}->{a/2:.2f} d: start {S[0]:.2f}, passes 10 on day {ex.day_passing(t,S)}, day60 {S[-1]:.2f}"
              f" | own ASM1 day {ex.day_passing(te, o.y[SP.index('SNH')])}, day60 {o.y[SP.index('SNH')][-1]:.2f}")

    print("== a settler that loses 0.2 % of the solids it receives, 10 C")
    for qw in (100., 108., 92., 92.3, 92.5):
        p = ex.plant.parameter_values({"wastage.out": qw, "tank.T": 283.15, "settler.capture_efficiency": .998})
        r = ex.plant.steady_state(p)
        real = 1 / (qw / 500 + .002 * (2000 - qw) / 500)
        print(f"Qw {qw}: V/Qw {500/qw:.2f} d, true SRT {real:.3f} d, ammonia {ex.plant.named_state(r.state)['tank']['SNH']:.2f}, {r.converged}")

    fig, (l, r) = plt.subplots(1, 2, figsize=(11, 4.3))
    for T, c in ((10, "tab:blue"), (15, "tab:orange"), (20, "tab:red")):
        lim = 1 / (.8 * TH ** (T - 20) / 1.2 - .05 * TH ** (T - 20))
        ages = np.concatenate([np.linspace(1.2, lim, 8), lim + np.geomspace(.005, 12 - lim, 30)])
        l.plot(ages, [ex.steady(float(a), T)[1]["SNH"] for a in ages], color=c, label=f"simulation, {T} °C")
        s = np.array([.35, .5, 1, 2, 3, 5, 10, 20, 30])
        l.plot([hand(T, x) for x in s], s, "o", ms=5, mfc="none", color=c)
        r.plot(*curves[8, T], color=c, label=f"{T} °C")
    l.plot([], [], "o", mfc="none", color="k", label="hand formula")
    l.set(xlim=(1, 12), ylim=(0, 40), xlabel="sludge age (d)", ylabel="effluent ammonia (mg N/L)", title="Steady state")
    r.set(xlim=(0, 60), ylim=(0, 40), xlabel="days after the wastage is doubled", ylabel="effluent ammonia (mg N/L)", title="Sludge age changed from 8 d to 4 d")
    for ax in (l, r):
        ax.axhline(10, color="grey", ls="--", lw=1); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("solution.png", dpi=150)
