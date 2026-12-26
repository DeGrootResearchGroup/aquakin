"""Why do nitrifiers wash out?  Computer exercise, two hours.

You need:   pip install "aquakin[plot]"
Run it:     python exercise.py        (one to two minutes; it also writes exercise.png)

The plant: one aerated tank, a settler, return sludge, and sludge wastage.

    1000 m3/d sewage --> [ aerated tank, 500 m3 ] --+--> [ settler ] --> effluent
        40 mg N/L ammonia        ^                  |         |
                                 |                  v         |
                                 |               wastage      |
                                 +------- return sludge ------+

Sludge is wasted straight from the tank and the settler loses no solids, so
        sludge age (SRT) = tank volume / wastage flow
The biology is ASM1, the standard activated sludge model. Time is in days,
flow in m3/d, concentration in mg/L (= g/m3).

Look for "YOUR TURN". Everything else can stay as it is.
"""

import aquakin
import jax.numpy as jnp
import numpy as np
from aquakin.plant import IdealClarifier, SetpointSplitter

VOLUME = 500.0      # m3
FLOW = 1000.0       # m3/d
OXYGEN = 2.0        # mg O2/L, held by an oxygen controller
LIMIT = 10.0        # mg N/L: above this we say that nitrification has failed

# Settled sewage, mg/L (COD for the first four, N for the next three, alkalinity in mmol/L)
SEWAGE = {
    "SI": 30.0, "SS": 100.0, "XI": 25.0, "XS": 125.0,
    "SNH": 40.0, "SND": 2.0, "XND": 5.0, "SALK": 8.0,
}

model = aquakin.load_model("asm1")


# ---------------------------------------------------------------- the plant
def build_plant():
    plant = aquakin.Plant("one_tank", time_unit="d")
    plant.add_unit(aquakin.CSTRUnit(
        "tank", model, volume=VOLUME, input_port_names=["feed", "return"],
        conditions={"T": 293.15}, aeration=aquakin.Aeration(do_setpoint=OXYGEN)))
    plant.add_unit(SetpointSplitter("wastage", model, {"out": VOLUME / 10.0},
                                    remainder_port="to_settler"))
    plant.add_unit(IdealClarifier("settler", model, underflow_Q=FLOW, capture_efficiency=1.0))
    plant.add_influent("feed", model.influent(SEWAGE, Q=FLOW), to="tank.feed")
    plant.connect("tank", "wastage")
    plant.connect("wastage.to_settler", "settler")
    plant.connect("settler.underflow", "tank.return")
    plant.register_stream("effluent", "settler.overflow")
    plant.register_stream("waste", "wastage.out")
    return plant


plant = build_plant()


def settings(srt, celsius):
    """The plant's settings at a sludge age (d) and a temperature (C)."""
    return plant.parameter_values({"wastage.out": VOLUME / srt, "tank.T": celsius + 273.15})


def steady(srt, celsius):
    """Run the plant until nothing changes any more. Returns (state, tank concentrations)."""
    result = plant.steady_state(settings(srt, celsius))    # starts from healthy sludge
    if not result.converged:
        raise RuntimeError(f"no steady state found at SRT {srt} d, {celsius} C")
    return result.state, plant.named_state(result.state)["tank"]


def minimum_srt(celsius, limit=LIMIT):
    """Smallest sludge age (d) at which the steady effluent ammonia is at most `limit`."""
    low, high = 0.8, 20.0                      # fails at `low`, works at `high`
    while high - low > 0.001:
        middle = (low + high) / 2
        if steady(middle, celsius)[1]["SNH"] <= limit:
            high = middle
        else:
            low = middle
    return high


def after_change(srt_before, srt_after, celsius, days=60.0):
    """Steady at srt_before; at day 0 the wastage changes. Returns (days, ammonia, nitrifiers)."""
    start, _ = steady(srt_before, celsius)
    t = jnp.linspace(0.0, days, 601)
    run = plant.solve(t_span=(0.0, days), t_eval=t, y0=start, params=settings(srt_after, celsius))
    return (np.asarray(run.t), np.asarray(run.stream("effluent").C_named("SNH")),
            np.asarray(run.C_named("tank", "XB_A")))


def day_passing(t, ammonia, limit=LIMIT):
    """The day ammonia first passes the limit, or None if it never does."""
    above = np.flatnonzero(ammonia > limit)
    if len(above) == 0:
        return None
    i = above[0]
    if i == 0:
        return 0.0
    return float(np.interp(limit, ammonia[i - 1:i + 1], t[i - 1:i + 1]))


# ---------------------------------------------------------------- the lecture formula
def hand_minimum_srt(celsius, S, O=OXYGEN):
    """1/SRTmin = muA*S/(K_NH+S) * O/(K_OA+O) - bA

    S is the ammonia (mg N/L) and O the oxygen (mg/L) that the nitrifiers live in.
    """
    muA, bA = 0.80, 0.05          # 1/d, both at 20 C
    K_NH, K_OA = 1.0, 0.4         # mg/L
    theta = 1.10757               # muA and bA both change by theta**(T - 20)
    # YOUR TURN (part 3): correct muA and bA to the temperature, then return SRTmin in days.
    return None


# ---------------------------------------------------------------- the exercise
def main():
    print("PART 1. One plant: sludge age 8 d, 10 C")
    # YOUR TURN: try another sludge age and temperature. Where does the ammonia go?
    _, tank = steady(srt=8.0, celsius=10.0)
    print(f"  effluent ammonia {tank['SNH']:.2f} mg N/L, nitrate {tank['SNO']:.1f} mg N/L")
    print(f"  nitrifiers {tank['XB_A']:.0f}, heterotrophs {tank['XB_H']:.0f} mg COD/L")

    print("\nPART 2. Steady effluent ammonia (mg N/L) against sludge age")
    # YOUR TURN: add sludge ages around the point where each column jumps.
    ages = [1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0]
    print("  SRT (d)    10 C    15 C    20 C")
    curves = {T: [steady(a, T)[1]["SNH"] for a in ages] for T in (10, 15, 20)}
    for i, a in enumerate(ages):
        print(f"  {a:6.1f}  " + "".join(f"{curves[T][i]:8.2f}" for T in (10, 15, 20)))

    print(f"\nPART 3. Minimum sludge age for effluent ammonia <= {LIMIT:g} mg N/L")
    for T in (10, 15, 20):
        hand = hand_minimum_srt(T, S=LIMIT)
        hand = "fill in hand_minimum_srt()" if hand is None else f"{hand:.2f} d"
        print(f"  {T} C: simulation {minimum_srt(T):.2f} d, by hand: {hand}")
    # YOUR TURN: what does the formula give with S = 40, the sewage's ammonia? Why is that
    # not the same question?

    print("\nPART 4. Sludge age 8 d at 10 C; at day 0 the wastage is doubled (sludge age 4 d)")
    # YOUR TURN: guess first! Then try 15 C, and a start at 6 d.
    t, ammonia, nitrifiers = after_change(srt_before=8.0, srt_after=4.0, celsius=10.0)
    for day in (0, 2, 5, 10, 20, 40, 60):
        i = int(np.argmin(abs(t - day)))
        print(f"  day {day:2d}: ammonia {ammonia[i]:5.1f} mg N/L, nitrifiers {nitrifiers[i]:5.1f} mg COD/L")
    day = day_passing(t, ammonia)
    print("  ammonia never passes the limit" if day is None
          else f"  ammonia passes {LIMIT:g} mg N/L after {day:.1f} days")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for T in curves:
        left.plot(ages, curves[T], "o-", label=f"{T} C")
    left.set(xlabel="sludge age (d)", ylabel="effluent ammonia (mg N/L)", title="Steady state")
    right.plot(t, ammonia)
    right.set(xlabel="days after doubling the wastage", ylabel="effluent ammonia (mg N/L)",
              title="10 C, sludge age 8 d to 4 d")
    for ax in (left, right):
        ax.axhline(LIMIT, color="grey", ls="--", lw=1)
    left.legend()
    fig.tight_layout()
    fig.savefig("exercise.png", dpi=150)
    print("\nFigure written to exercise.png")


if __name__ == "__main__":
    main()
