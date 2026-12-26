from scen import *
L = lambda r: f"gas {r['new'][0]:.0f} (d {r['new'][0]-r['base'][0]:+.0f}) CH4 {r['new'][0]*r['new'][1]/100:.0f} (d {(r['new'][0]*r['new'][1]-r['base'][0]*r['base'][1])/100:+.0f}) VFA {r['new'][2]:.0f} alk {r['new'][3]:.0f} pH {r['pH1']:.2f} {r['ok']}"
for tag in X: print(f"{tag:8} 165@35", L(scenario(tag, traj=False)), flush=True)
mild, base, hard = dict(th_h=1.024, th_m=1.05), {}, dict(th_h=1.07, th_m=1.10)
for tag in ("KS_0.25", "km_0.25", "km_0.15"):
    for n, k in (("mild", mild), ("mid", base), ("hard", hard), ("hard+affinity x1.85", dict(xK=1.85, **hard))):
        try: print(f"{tag:8} 165@31 {n:20}", L(scenario(tag, T=31., traj=False, **k)), flush=True)
        except Exception as e: print(tag, n, repr(e)[:300])
print("naive T only 165@31", L(scenario("KS_0.25", T=31., traj=False, th_h=1., th_m=1.)))
print("125@31", L(scenario("KS_0.25", Q=125, T=31., traj=False)))
for Q in (200, 250, 300): print("km", Q, "@31", L(scenario("km_0.25", Q=Q, T=31., traj=False)), flush=True)
