"""``model_fingerprint`` reads a model through the loader's own checks."""

import pytest

from aquakin.schema.loader import model_fingerprint, shipped_model_names, shipped_model_text

#: The fingerprint of every shipped model, computed on ``main`` before
#: ``model_fingerprint`` read its YAML through ``resolve_model_data``. A
#: saved spec or study records these, so the change of route must not move
#: them. An agreed edit to a shipped model changes its entry here.
SHIPPED = {
    "adm1": "d582d93bb49c236be0f9ea02c4a32a8310677f0c42cde1e46ff0aa0d996ce6de",
    "asm1": "bca960883e4d4af85e5a7618ec5c6c912d414be4328d99bbfb3d60df32f147c7",
    "asm1_ammonia_limitation": "2f87c5f5cac97ff338df499931314e00f4575d9df807d03bc46f459bb9a39807",
    "asm2d": "6365b69cea42fe17e19e04eea07f5362cce9b581da9ff5dc260c8777b4fc5664",
    "asm2d_chemp": "5b4a968e3bd04c3904af7a285b1e90c821ffdae4baa8306c6389de80d6645b32",
    "asm2d_tud": "89955a9a9f833c9029d0bd433e1103e8e2705d886836b36e36d4f510623836ee",
    "asm3": "fb3ceab6e8db269f9eb205f4378ed58ce5953686cd9b99105713aca888ac9aca",
    "asm3_2step": "2edfa749947c084a468fca5a3bd1688d4c02025a9c4887b0c129196b2c1d2f7e",
    "asm3_2step_anammox": "f66d0b9a041c0715c3b0075cc73c5d16c639b53f8eba29c2f451ac7d484e4b66",
    "asm3_2step_comammox": "3c5b39a51c561aed57192cf151f28990759e0158c9147215895004dc5144aa4c",
    "asm3_2step_n2o": "ba24f768a819c663cf4ebdf7bd477340b1d31154cd5e5398f631363c1e63af36",
    "asm3_2step_n2o_nhx": "6b415dcf5b78f11c9eb90bcbda589e46f6c375d02669538b42a140cc5fdfc745",
    "asm3_biop": "12f6e96573124adc273615d0e1f0fe84e3df4c4f93c331befea02bc20a859c57",
    "asmn_n2o": "f0c32018cc99a2b66eb0783f03ee991889464ac084dc09adb622112b2f7f99ed",
    "ozone_bromate": "6c2432dbdb0dfd2e1bb9ed8929eb4f0044b721873a63b578ef8bb69ce447567a",
    "precipitation_metal_phosphate": "9ce8aaf343c7ccb7755dc20d7dcbf24b2f7b1ccdf32301950978f5687e4c9702",
    "precipitation_metal_phosphate_bounded": "cf4320fce3c390f6d6447a1fba908984e2801356e03204baf05698c061525e86",
    "precipitation_metal_phosphate_equilibrium": "f2f5b40c5897b28f136a4af050f73947c81fd0138faba8dae565966f59f8a1ab",
    "precipitation_struvite_calcite": "cbbffc6eba950247821eeb89841088dca17f4323419bba7c425b5a133f3279c5",
    "uv_h2o2": "477f011b6d3b176843d1fef0069cb796064a6df1b70588b781e8780cdc0fbcb1",
    "wats_sewer": "3f6870becde65576334ffee24382cb44857f091cf93026224c1e39109797ca25",}


def test_every_shipped_model_is_recorded():
    """The record covers exactly the shipped models, so a new one is not left
    out of the check below."""
    assert sorted(SHIPPED) == shipped_model_names()


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_a_shipped_model_s_fingerprint_is_unchanged(name):
    """Each shipped model's fingerprint equals the value recorded on ``main``."""
    assert model_fingerprint(shipped_model_text(name), name) == SHIPPED[name]


def test_a_model_that_is_not_a_mapping_is_refused_by_the_loader_s_message():
    """A YAML list is refused with the loader's ``ValueError``, not a
    ``TypeError`` from inside the ``extends`` resolution."""
    with pytest.raises(ValueError, match="Top-level YAML in chain must be a mapping, got list"):
        model_fingerprint("- a\n- b\n", "chain")


def test_text_that_is_not_yaml_is_refused_with_a_value_error_naming_the_source():
    """A parser error becomes the loader's ``ValueError`` naming the source,
    as every model loader gives, rather than a raw ``yaml.YAMLError``."""
    with pytest.raises(ValueError, match=r"(?s)Failed to parse YAML from broken: .*expected the node content"):
        model_fingerprint("model: [\n", "broken")
