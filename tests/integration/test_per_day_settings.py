"""Settings stated per day on any clock (#1917).

A biofilm's transport settings and the flow of a laboratory characterization
are documented per day. A model written per hour once read them per hour, so the
same film diffused 24 times faster than the same model written per day.
"""

import math
import re
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate._common import native_units_per_day
from aquakin.plant import IFASUnit, InfluentExpression, Plant

#: First-order decay of the substrate, 240 per day.
K_PER_DAY = 240.0


@pytest.fixture(scope="module", params=["d", "h", "s"])
def film_model(request, tmp_path_factory):
    """One film model, ``S -> 0`` beside an inert solid, written on three clocks."""
    unit = request.param
    k = K_PER_DAY / native_units_per_day(unit)
    path = tmp_path_factory.mktemp("film") / f"film_{unit}.yaml"
    path.write_text(f"""
model: {{name: film_{unit}, version: "1.0", description: First-order film., references: []}}
species:
  - {{name: S, description: substrate, units: g/m3, default_concentration: 0.0}}
  - {{name: X, description: solid, phase: particulate, units: gCOD/m3, default_concentration: 0.0}}
conditions: []
reactions:
  - name: use
    description: first order
    rate: "k * [S]"
    parameters: {{k: {{value: {k!r}, units: "1/{unit}"}}}}
    stoichiometry: {{S: -1.0}}
""")
    model = aquakin.load_model_from_file(path)
    assert model.time_unit == unit
    return model


def test_the_units_in_a_day():
    assert native_units_per_day("d") == 1.0
    assert native_units_per_day("h") == 24.0
    assert native_units_per_day(None) == 1.0  # no unit, no day to convert to


@pytest.mark.parametrize("D_bl", [None, 3.0e-4])
def test_an_ifas_tank_on_any_model_clock_matches_the_closed_form(film_model, D_bl):
    """The bulk of a tank with a first-order film: the slab's flux
    ``sqrt(k D) tanh(L sqrt(k / D)) S`` behind the boundary layer's
    ``D_bl / L_bl``, all per day."""
    D, L, L_bl, area, dilution = 1.0e-4, 5.0e-4, 1.0e-4, 250.0, 40.0
    plant = Plant("p", time_unit="d")
    plant.add_unit(IFASUnit(
        "film", film_model, volume=100.0, input_port_names=["in"], specific_surface_area=500.0,
        fill_fraction=0.5, biofilm_thickness=L, n_layers=40, biofilm_reactions=["use"],
        diffusivity=D, boundary_diffusivity=D_bl, boundary_layer=L_bl,
    ))
    plant.add_influent("feed", InfluentExpression(
        film_model, Q=4000.0, composition={"S": 100.0}, time_unit="d"), to="film.in")
    bulk = float(plant.steady_state().state[0])
    film = math.sqrt(K_PER_DAY * D) * math.tanh(L * math.sqrt(K_PER_DAY / D))
    transfer = 1.0 / (L_bl / (D_bl or D) + 1.0 / film)
    exact = dilution * 100.0 / (dilution + area * transfer)
    # Second order in the layer: 40 layers leave 2e-5 on this film.
    assert bulk == pytest.approx(exact, rel=1e-4)


def test_a_biofilm_reactors_per_day_settings_hold_on_any_clock(film_model):
    """Diffusion, attachment, detachment and the feed, together: the reactor's
    end state after 0.05 d is the one the model written per day gives."""
    days = native_units_per_day(film_model.time_unit)
    reactor = aquakin.BiofilmReactor(
        film_model, aquakin.SpatialConditions.uniform(), n_layers=3, thickness=5e-4,
        area_per_volume=250.0, diffusivity=1e-4, boundary_layer=1e-4, k_att=2.0, k_det=30.0,
        feed=jnp.array([100.0, 10.0]), dilution_rate=40.0, fixed_mask=jnp.array([False, False]),
        settings=aquakin.SolverSettings(rtol=1e-9, atol=1e-10),
    )
    C0 = jnp.zeros((4, 2)).at[1:, 1].set(1000.0)
    end = reactor.solve(C0, t_span=(0.0, 0.05 * days)).profile[-1]
    np.testing.assert_allclose(np.asarray(end), _reference_film(0.05), rtol=1e-6)


def _reference_film(t):
    """The same film as a linear ODE per day, solved by a matrix exponential."""
    from scipy.linalg import expm

    dz, D, area = 5e-4 / 3, 1e-4, 250.0
    # The boundary layer (1e-4 m of water) in series with half the first layer.
    kL = 1.0 / (1e-4 / D + 0.5 * dz / D)
    M, b = np.zeros((8, 8)), np.zeros(8)  # S in the 4 compartments, then X
    M[0, 0], b[0] = -40.0 - area * kL, 4000.0
    M[0, 1] = area * kL
    for j in (1, 2, 3):
        M[j, j] -= K_PER_DAY
    M[0, 0] -= K_PER_DAY
    M[1, 0], M[1, 1] = kL / dz, M[1, 1] - kL / dz
    for a, c in ((1, 2), (2, 1), (2, 3), (3, 2)):
        M[a, c] += D / dz**2
        M[a, a] -= D / dz**2
    M[4, 4], b[4] = -40.0 - 2.0, 400.0  # the feed's solid; what attaches leaves the bulk
    M[5, 4] = 2.0 / (area * dz)
    for j in (5, 6, 7):
        M[j, j] -= 30.0
        M[4, j] += 30.0 * area * dz
    y0 = np.array([0, 0, 0, 0, 0, 1000.0, 1000.0, 1000.0])
    steady = -np.linalg.solve(M, b)
    y = steady + expm(M * t) @ (y0 - steady)
    return y.reshape(2, 4).T


def test_a_characterized_flow_is_per_day_on_an_hourly_model(tmp_path):
    """24000 m3/d is 1000 m3/h, and 24000 m3/d again on a day plant."""
    text = (Path(aquakin.__file__).parent / "models" / "asm1.yaml").read_text()
    path = tmp_path / "asm1_hourly.yaml"
    path.write_text(re.sub(r"(units: .*)\bd\b", r"\1h", text))
    hourly = aquakin.load_model_from_file(path)
    assert hourly.time_unit == "h"
    lab = dict(flow=24000.0, total_cod=420.0, tkn=34.4)
    feed = aquakin.characterize_influent(hourly, **lab)
    assert float(feed.at(0.0).Q) == pytest.approx(1000.0, rel=1e-12)
    assert float(feed.in_time_unit("d").at(0.0).Q) == pytest.approx(24000.0, rel=1e-12)
    daily = aquakin.characterize_influent(aquakin.load_model("asm1"), **lab)
    assert float(daily.at(0.0).Q) == 24000.0
