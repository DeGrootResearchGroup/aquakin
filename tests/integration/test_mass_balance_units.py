"""The mass balance of one aerated tank, its oxygen declared in g, kg and mol per m3.

Every other term of the balance weighs a species by its declared unit; the oxygen
aeration brings in was summed as it stood, so an oxygen in kg/m3 gave a COD balance
about 100 % off and blamed a sound plant (#1915).
"""

import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.cstr import Aeration

MODEL = """
model: {{name: aerated, version: "1.0", description: one substrate oxidized by oxygen}}
species:
  - {{name: S, description: substrate, units: gCOD/m3, default_concentration: 100.0,
      composition: {{COD: 1.0}}}}
  - {{name: SO, description: oxygen, units: "{unit}", default_concentration: 0.0,
      composition: {{COD: {cod}}}}}
reactions:
  - name: oxidation
    description: first order
    rate: "k * [S]"
    parameters: {{k: {{value: 5.0, units: "1/d"}}}}
    stoichiometry: {{S: -1.0, SO: {yield_}}}
"""
V, D, K, KLA, SAT, S0, DAYS = 100.0, 1.0, 5.0, 200.0, 8.0, 100.0, 5.0


def _oxygen_transferred():
    """g O2 over the run: ``V * kLa * integral(SAT - SO)``, of the two linear ODEs
    ``S' = D (S0 - S) - K S`` and ``SO' = kLa (SAT - SO) - D SO - K S``."""
    a, b = D + K, D + KLA
    steady, falls = S0 * D / a, S0 * K / a  # S = steady + falls exp(-a t)
    level, slow = (KLA * SAT - K * steady) / b, K * falls / (a - b)
    # SO = level + slow exp(-a t) + fast exp(-b t), from 0
    fast = -level - slow
    integral = (
        level * DAYS
        + slow * (1 - np.exp(-a * DAYS)) / a
        + fast * (1 - np.exp(-b * DAYS)) / b
    )
    return V * KLA * (SAT * DAYS - integral)


@pytest.mark.parametrize(
    "unit, cod, per_gram", [("gO2/m3", -1.0, 1.0), ("kgO2/m3", -1.0, 1e-3), ("molO2/m3", -32.0, 1 / 32)]
)
@pytest.mark.parametrize("integrated", [True, False])
def test_the_oxygen_supplied_is_in_grams_whatever_its_unit(tmp_path, unit, cod, per_gram, integrated):
    path = tmp_path / "aerated.yaml"
    path.write_text(MODEL.format(unit=unit, cod=cod, yield_=repr(-per_gram)))
    model = aquakin.load_model_from_file(path)
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=V, input_port_names=["in"],
                            aeration=Aeration(kla=KLA, do_sat=SAT * per_gram)))
    plant.add_influent("feed", model.influent({"S": S0}, Q=D * V), to="tank")
    # Closest together at the start, where the oxygen rises within minutes.
    times = DAYS * np.linspace(0.0, 1.0, 1001) ** 3
    solution = plant.solve((0.0, DAYS), t_eval=times, rtol=1e-9,
                           atol=1e-9 * per_gram, balance=integrated)
    balance = plant.mass_balance(solution, components=("COD",))
    rtol = 1e-7 if integrated else 1e-4  # the trapezoid's own error over the saved times
    assert balance.gas_detail["aeration_O2"] == pytest.approx(_oxygen_transferred(), rel=rtol)
    assert abs(balance["COD"].relative_imbalance) < rtol
