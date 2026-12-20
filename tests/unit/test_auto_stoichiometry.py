"""Conservation-derived (`auto` / `?`) stoichiometric coefficients (issue #291,
Phase 2).

A coefficient written ``auto`` is left unknown and solved at compile time from
the reaction's declared conservation laws (its ``conserved_for``, or the model
default), using the per-species ``composition:`` content. These tests pin:

- a single ``auto`` coefficient is solved so the reaction conserves, and the
  resolved value is baked into the (numeric) stoichiometry matrix;
- two coupled ``auto`` coefficients are solved from two balances;
- ``?`` is accepted as an alias for ``auto``;
- the clear errors: no ``conserved_for``, an under-determined system, an
  inconsistent (over-determined) system, and a parameter-expression neighbour
  (deferred to a later phase).
"""

import textwrap

import pytest

import aquakin


def _load(tmp_path, body, name="auto.yaml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return aquakin.load_model_from_file(p)


def test_auto_solves_single_coefficient_from_cod(tmp_path):
    # S_S -2, X +1 destroys 1 gCOD, so the O2 electron-acceptor demand must be -1.
    net = _load(tmp_path, """
        model: {name: auto_cod}
        conserved_for: [COD]
        species:
          - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
          - {name: S_O, units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
          - {name: X,   units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
        reactions:
          - name: growth
            rate: "mu * [S_S] * [X]"
            parameters: {mu: {value: 1.0}}
            stoichiometry: {S_S: -2.0, S_O: auto, X: 1.0}
        """)
    j = net.species_index["S_O"]
    assert float(net.stoich_matrix[0, j]) == pytest.approx(-1.0, abs=1e-12)
    # The compiled model conserves COD by construction, and the coefficient is
    # numeric (not a parameter-dependent entry).
    assert net.check_conservation(atol=1e-12, rtol=0) == []
    assert net.stoich_dynamic == []


def test_auto_solves_two_coupled_coefficients(tmp_path):
    # Two unknowns (S_O from COD, S_NH from N) solved from the two balances.
    net = _load(tmp_path, """
        model: {name: auto_cod_n}
        species:
          - {name: S_S,  units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.05}}
          - {name: S_O,  units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
          - {name: S_NH, units: gN/m3,   default_concentration: 1.0, composition: {N: 1.0}}
          - {name: X,    units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.10}}
        reactions:
          - name: growth
            conserved_for: [COD, N]
            rate: "mu * [S_S]"
            parameters: {mu: {value: 1.0}}
            stoichiometry: {S_S: -2.0, X: 1.0, S_O: auto, S_NH: auto}
        """)
    assert float(net.stoich_matrix[0, net.species_index["S_O"]]) == pytest.approx(-1.0)
    assert float(net.stoich_matrix[0, net.species_index["S_NH"]]) == pytest.approx(0.0, abs=1e-12)
    assert net.check_conservation(atol=1e-12, rtol=0, quantities=["COD", "N"]) == []


def test_question_mark_is_an_alias(tmp_path):
    net = _load(tmp_path, """
        model: {name: auto_qmark}
        conserved_for: [COD]
        species:
          - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
          - {name: S_O, units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
        reactions:
          - name: oxidation
            rate: "k * [S_S]"
            parameters: {k: {value: 1.0}}
            stoichiometry: {S_S: -1.0, S_O: "?"}
        """)
    assert float(net.stoich_matrix[0, net.species_index["S_O"]]) == pytest.approx(-1.0)


def test_auto_without_conserved_for_raises(tmp_path):
    with pytest.raises(ValueError, match="no quantities to conserve"):
        _load(tmp_path, """
            model: {name: auto_noconserve}
            species:
              - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
              - {name: S_O, units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
            reactions:
              - name: r
                rate: "k * [S_S]"
                parameters: {k: {value: 1.0}}
                stoichiometry: {S_S: -1.0, S_O: auto}
            """)


def test_auto_underdetermined_raises(tmp_path):
    # The auto species (X) carries no content in the only conserved quantity, so
    # the balance cannot constrain it: under-determined.
    with pytest.raises(ValueError, match="under-determined"):
        _load(tmp_path, """
            model: {name: auto_under}
            conserved_for: [COD]
            species:
              - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
              - {name: X,   units: gN/m3,   default_concentration: 1.0, composition: {N: 1.0}}
            reactions:
              - name: r
                rate: "k * [S_S]"
                parameters: {k: {value: 1.0}}
                stoichiometry: {S_S: -1.0, X: auto}
            """)


def test_auto_inconsistent_overdetermined_raises(tmp_path):
    # One unknown, two balances it cannot satisfy at once: the known side leaves a
    # COD deficit but no N deficit, and the auto species carries both -- so closing
    # COD opens N. Inconsistent.
    with pytest.raises(ValueError, match="cannot conserve all"):
        _load(tmp_path, """
            model: {name: auto_incons}
            conserved_for: [COD, N]
            species:
              - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
              - {name: X,   units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 1.0}}
            reactions:
              - name: r
                rate: "k * [S_S]"
                parameters: {k: {value: 1.0}}
                stoichiometry: {S_S: -1.0, X: auto}
            """)


def _symbolic_growth(tmp_path):
    # Yield-dependent O2 demand: SS coeff = -1/Y_H, SO solved from COD. The derived
    # coefficient must conserve COD for EVERY Y_H, not just the nominal value.
    return _load(tmp_path, """
        model: {name: auto_paramexpr}
        conserved_for: [COD]
        parameters: {Y_H: {value: 0.67}}
        species:
          - {name: SS,  units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
          - {name: SO,  units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
          - {name: XBH, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
        reactions:
          - name: growth
            rate: "mu * [SS] * [XBH]"
            parameters: {mu: {value: 1.0}}
            stoichiometry: {SS: "0.0 - 1.0 / Y_H", XBH: 1.0, SO: auto}
        """)


def test_auto_parameter_expression_resolves_and_conserves_for_all_yields(tmp_path):
    import numpy as np
    net = _symbolic_growth(tmp_path)
    # The derived coefficient is parameter-dependent (a stoich_dynamic entry), not
    # a baked constant.
    assert net.stoich_dynamic, "expected a parameter-dependent (dynamic) coefficient"
    j = net.species_index["SO"]
    for Y in (0.4, 0.67, 0.9):
        p = np.array(net.default_parameters())
        p[net.param_index["Y_H"]] = Y
        coef = float(net.compute_stoich(p)[0, j])
        assert coef == pytest.approx((Y - 1.0) / Y, rel=1e-9)   # SO = (Y-1)/Y
        assert net.check_conservation(atol=1e-9, rtol=0, params=p, quantities=["COD"]) == []


def test_auto_parameter_expression_coefficient_is_differentiable(tmp_path):
    """jax.grad flows through the derived (yield-dependent) coefficient: d(SO)/dY_H
    of the resolved -1/Y_H + 1 is +1/Y_H^2."""
    import jax
    import jax.numpy as jnp
    net = _symbolic_growth(tmp_path)
    j, iY = net.species_index["SO"], net.param_index["Y_H"]
    base = net.default_parameters()

    def so_coeff(Y):
        p = base.at[iY].set(Y)
        return net.compute_stoich(p)[0, j]

    g = jax.grad(so_coeff)(0.67)
    assert jnp.isfinite(g)
    assert float(g) == pytest.approx(1.0 / 0.67**2, rel=1e-6)


def test_auto_skips_reactions_without_auto_coefficients(tmp_path):
    """A model mixing a fully-numeric reaction with an `auto` one: the numeric
    reaction is passed through untouched (the `if not auto_species: continue`
    branch), the auto one is resolved. Every prior test used auto-only reactions."""
    net = _load(tmp_path, """
        model: {name: auto_mixed}
        conserved_for: [COD]
        species:
          - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
          - {name: S_O, units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
          - {name: X,   units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
        reactions:
          - name: decay
            rate: "b * [X]"
            parameters: {b: {value: 0.1}}
            stoichiometry: {X: -1.0, S_S: 1.0}
          - name: growth
            rate: "mu * [S_S] * [X]"
            parameters: {mu: {value: 1.0}}
            stoichiometry: {S_S: -2.0, S_O: auto, X: 1.0}
        """)
    i_decay = net.reaction_names.index("decay")
    i_growth = net.reaction_names.index("growth")
    # Numeric reaction untouched.
    assert float(net.stoich_matrix[i_decay, net.species_index["X"]]) == pytest.approx(-1.0)
    assert float(net.stoich_matrix[i_decay, net.species_index["S_S"]]) == pytest.approx(1.0)
    assert float(net.stoich_matrix[i_decay, net.species_index["S_O"]]) == pytest.approx(0.0, abs=1e-12)
    # Auto reaction resolved (S_S -2 destroys 1 gCOD/unit -> S_O demand -1).
    assert float(net.stoich_matrix[i_growth, net.species_index["S_O"]]) == pytest.approx(-1.0)
    assert net.check_conservation(atol=1e-12, rtol=0) == []


def test_symbolic_auto_drops_structural_zero_weight_terms(tmp_path):
    """The symbolic (parameter-expression) auto path emits each coefficient as a
    weighted sum of the known coefficients, dropping structural-zero weights.

    Two conserved quantities (COD, N) with two auto unknowns (SO from COD, SN from
    N), and a parameter-expression known coefficient (the symbolic path):

    - SO's expression keeps the COD-bearing knowns (S_S, X) and DROPS the P-only
      inert Z, whose COD weight is a structural zero (exercises ``abs(w) > tol``);
    - SN has no N source among the knowns, so ALL its weights drop and it resolves
      to the literal ``"0.0"`` (exercises the ``terms else "0.0"`` branch).
    """
    import numpy as np
    net = _load(tmp_path, """
        model: {name: auto_symb_zero}
        conserved_for: [COD, N]
        parameters: {Y: {value: 0.6}}
        species:
          - {name: S_S, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
          - {name: SO,  units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
          - {name: SN,  units: gN/m3,   default_concentration: 1.0, composition: {N: 1.0}}
          - {name: X,   units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
          - {name: Z,   units: g/m3,    default_concentration: 1.0, composition: {P: 1.0}}
        reactions:
          - name: growth
            rate: "mu * [S_S]"
            parameters: {mu: {value: 1.0}}
            stoichiometry: {S_S: "0.0 - 1.0 / Y", X: 1.0, Z: 1.0, SO: auto, SN: auto}
        """)
    assert net.stoich_dynamic, "SO is parameter-dependent -> a dynamic coefficient"
    j_SO, j_SN, iY = net.species_index["SO"], net.species_index["SN"], net.param_index["Y"]
    for Y in (0.4, 0.6, 0.9):
        p = np.array(net.default_parameters())
        p[iY] = Y
        coef = net.compute_stoich(p)
        # SN -> constant 0.0 for every Y (all weight terms dropped).
        assert float(coef[0, j_SN]) == pytest.approx(0.0, abs=1e-12)
        # SO balances COD from S_S (-1/Y) and X (+1); Z's COD weight was dropped.
        assert float(coef[0, j_SO]) == pytest.approx((Y - 1.0) / Y, rel=1e-9)
        assert net.check_conservation(atol=1e-9, rtol=0, params=p, quantities=["COD"]) == []


def test_symbolic_auto_requires_square_system(tmp_path):
    # Two balances (COD, N) but a single auto unknown alongside a parameter
    # expression: the over-determined symbolic consistency would be
    # parameter-dependent, so it is rejected at compile time.
    with pytest.raises(ValueError, match="square system"):
        _load(tmp_path, """
            model: {name: auto_symb_over}
            conserved_for: [COD, N]
            parameters: {Y: {value: 0.5}}
            species:
              - {name: SS, units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.05}}
              - {name: SO, units: gO2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
              - {name: X,  units: gCOD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.10}}
            reactions:
              - name: growth
                rate: "mu * [SS]"
                parameters: {mu: {value: 1.0}}
                stoichiometry: {SS: "0.0 - 1.0 / Y", X: 1.0, SO: auto}
            """)


def test_compiling_leaves_the_spec_as_written():
    """compile_model resolves `auto` for the model it builds, not in the spec it
    is given: the spec still says `auto`, so compiling it again (or writing it
    back) gives the same model."""
    from aquakin.core.compiler import compile_model
    from aquakin.schema.model_spec import ModelSpec

    spec = ModelSpec.model_validate(
        {
            "model": {"name": "auto_spec"},
            "conserved_for": ["COD"],
            "species": [
                {"name": "S", "units": "g/m3", "composition": {"COD": 1.0}},
                {"name": "O", "units": "g/m3", "composition": {"COD": -1.0}},
            ],
            "reactions": [
                {
                    "name": "r",
                    "rate": "k * [S]",
                    "parameters": {"k": {"value": 1.0}},
                    "stoichiometry": {"S": -1, "O": "auto"},
                }
            ],
        }
    )
    first = compile_model(spec)
    assert spec.reactions[0].stoichiometry == {"S": -1.0, "O": "auto"}
    again = compile_model(spec)
    j = first.species_index["O"]
    assert float(first.stoich_matrix[0, j]) == float(again.stoich_matrix[0, j]) == -1.0


_CASE_MISMATCH = """
    model: {{name: auto_case}}
    conserved_for: [COD]
    species:
      - {{name: SS, default_concentration: 1.0, composition: {{COD: 1.0}}}}
      - {{name: XB, composition: {{{xb_key}: 1.0}}}}
      - {{name: SO, composition: {{COD: -1.0}}}}
    reactions:
      - name: R
        rate: "k * [SS]"
        parameters: {{k: {{value: 0.1}}}}
        stoichiometry: {{SS: -1.5, XB: 1, SO: auto}}
    """


def test_auto_refuses_a_composition_key_differing_only_by_case(tmp_path):
    """XB's content declared as `cod` would be read as no COD, giving SO = -1.5
    instead of -0.5 (#1483): refused, and writing `COD` as advised gives -0.5."""
    with pytest.raises(ValueError, match=r"'XB' declares 'cod' .* so write 'COD'"):
        _load(tmp_path, _CASE_MISMATCH.format(xb_key="cod"))
    net = _load(tmp_path, _CASE_MISMATCH.format(xb_key="COD"), name="fixed.yaml")
    assert float(net.stoich_matrix[0, net.species_index["SO"]]) == pytest.approx(-0.5, rel=1e-12)


def test_symbolic_auto_keeps_a_small_nonzero_weight(tmp_path):
    """A weight far below 1e-9 that is not a structural zero is kept (#1483): SN
    carries 2e8 N per unit, so balancing X's 0.08 N gives SN = -0.08/2e8 = -4e-10
    on the parameter-expression path, the value the numeric path gives."""
    import numpy as np

    net = _load(tmp_path, """
        model: {name: auto_small}
        conserved_for: [N]
        parameters: {Y: {value: 0.6}}
        species:
          - {name: S,  default_concentration: 1.0, composition: {N: 0.0}}
          - {name: X,  default_concentration: 1.0, composition: {N: 0.08}}
          - {name: SN, default_concentration: 1.0, composition: {N: 2.0e8}}
        reactions:
          - name: growth
            rate: "mu * [S]"
            parameters: {mu: {value: 1.0}}
            stoichiometry: {S: "0.0 - 1.0 / Y", X: 1.0, SN: auto}
        """)
    coef = np.asarray(net.compute_stoich(net.default_parameters()))
    assert float(coef[0, net.species_index["SN"]]) == pytest.approx(-4.0e-10, rel=1e-12, abs=0)
