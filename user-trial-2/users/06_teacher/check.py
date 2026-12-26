import exercise as ex
src=open('exercise.py').read(); new=src.replace("    return None\n\n\n# ----------------------------------------------------------------","    f = theta ** (celsius - 20)\n    return 1 / (muA * f * S / (K_NH + S) * O / (K_OA + O) - bA * f)\n\n\n# ----------------------------------------------------------------"); assert new!=src
ns={"__name__":"x"}; exec(new,ns); print([ns["hand_minimum_srt"](T,S=10.) for T in (10,15,20)])
def ss(d):
    r=ex.plant.steady_state(ex.plant.parameter_values(d)); print(d, ex.plant.named_state(r.state)["tank"]["SNH"], r.converged)
ss({"wastage.out":96.3,"tank.T":283.15,"settler.capture_efficiency":.998})
for f in (lambda: ss({"wastage.Q":3}), lambda: ss({"wastage.out":62.5,"tank.T":10.}), lambda: ex.steady(0.4,10), lambda: ex.build_plant().set_temperature(283.15)):
    try: f()
    except Exception as e: print(repr(e)[:400])
