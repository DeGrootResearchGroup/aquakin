# Many solves of one plant

The first solve of a plant compiles it, which takes most of the time of a short run. A
sweep, a scan or a loop of your own is fast when its later solves reuse the compiled one.

## Pass the value as a parameter

A value that is one of the plant's parameters goes in `params`. `plant.parameter_names()`
lists them: the kinetic constants, and operating parameters such as an open-loop tank's
`kla`. Every later solve then compiles nothing:

```python
import aquakin
from aquakin.plant.bsm import build_bsm1

model = aquakin.load_model("asm1")
bsm1 = build_bsm1(model)
bsm1_feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
             "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
bsm1.add_influent("feed", model.influent(bsm1_feed, Q=18446.0))
start = bsm1.steady_state().state

p0 = bsm1.default_parameters()
i_kla = bsm1.parameter_index("tank3.kla")
for kla in (160.0, 200.0, 240.0):
    run = bsm1.solve(t_span=(0.0, 20.0), y0=start, params=p0.at[i_kla].set(kla))
    print(f"kLa {kla:.0f} 1/d: {bsm1.stream(run, 'effluent').C_named('SNH')[-1]:.2f} g N/m³")
# kLa 160 1/d: 5.12 g N/m³
# kLa 200 1/d: 2.60 g N/m³
# kLa 240 1/d: 1.73 g N/m³
```

% invisible-code-block: python
%     def ammonia(kla):
%         run = bsm1.solve(t_span=(0.0, 20.0), y0=start, params=p0.at[i_kla].set(kla))
%         return f"{bsm1.stream(run, 'effluent').C_named('SNH')[-1]:.2f}"
%     assert [ammonia(kla) for kla in (160.0, 200.0, 240.0)] == ["5.12", "2.60", "1.73"]

Here the first run took 18 s and each other about 1 s.

## What compiles again

- **An edit of the plant**, such as `bsm1.units["tank3"].volume = 1500.0`, and a new plant
  built for each value. A setting that is not a parameter needs one of these.
- **A gradient taken outside `jax.jit`.** Each call of `jax.grad(loss)(params)` compiles
  the solve inside `loss` afresh. Write `gradient = jax.jit(jax.grad(loss))` once and call
  `gradient(params)`.
- **Other solver settings**, such as another tolerance, or another number of times in
  `t_eval`. A new `t_span`, `y0` or set of values in `t_eval` does not.

## Memory in a long loop

JAX keeps what it traced for every compiled solve. aquakin therefore clears JAX's and
Equinox's tracing caches after every 20 solves that plants compile. The caches belong to
the whole Python process, so JAX code of your own may be traced once more, but it stays
compiled.

Linux also limits how many pieces of memory a process may map, and compiled code uses
many. If a process comes near the limit, aquakin clears the compiled functions too, your
own included, and each compiles again when it is next called. Results do not change.
