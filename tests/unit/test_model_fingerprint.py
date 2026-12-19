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
    "asm2d": "d06dfa602ea5540f00e6d807bfde58ef580b228fad3b04d43995e0b314049e70",
    "asm2d_chemp": "b497e8baf8edc4fcf41aa3073dcca20b6226436905ed4b69e9ca47a36a14e0f8",
    "asm2d_tud": "9a1ad17641242e2932692c030b1de42884dc4123010a3bdc36e892a6ba08192f",
    "asm3": "bbf75f30edb17b3299b7b2fd53872f115c080b73edb24a55b18de5ecd426e085",
    "asm3_2step": "27bf0cd9d28ade026bdfdabc4582ddb73ccf10f295825d2152b67e7456b7b624",
    "asm3_2step_anammox": "69c09ddac34cbdfd54791c34d5e303ae9ea3b5d9e53f19af1253466b5c1ff4a4",
    "asm3_2step_comammox": "2a081266ac56c766e512406338dfc5e92e026282a39314210170959c7e15d614",
    "asm3_2step_n2o": "424ffd4ee8dc14929a8d1456d8d774bebbe35d4db2b96cd81c1cc65da0030723",
    "asm3_2step_n2o_nhx": "9693bfc3a261b26ac3003d703e81b64b98d46dfe136517a938a8605233196232",
    "asm3_biop": "e81378e1c76d8f70e5cce7dded2e6bf6124709b3df007daec05ae2c8a3124759",
    "asmn_n2o": "f0c32018cc99a2b66eb0783f03ee991889464ac084dc09adb622112b2f7f99ed",
    "ozone_bromate": "6c2432dbdb0dfd2e1bb9ed8929eb4f0044b721873a63b578ef8bb69ce447567a",
    "precipitation_metal_phosphate": "9ce8aaf343c7ccb7755dc20d7dcbf24b2f7b1ccdf32301950978f5687e4c9702",
    "precipitation_metal_phosphate_bounded": "cf4320fce3c390f6d6447a1fba908984e2801356e03204baf05698c061525e86",
    "precipitation_metal_phosphate_equilibrium": "f2f5b40c5897b28f136a4af050f73947c81fd0138faba8dae565966f59f8a1ab",
    "precipitation_struvite_calcite": "cbbffc6eba950247821eeb89841088dca17f4323419bba7c425b5a133f3279c5",
    "uv_h2o2": "477f011b6d3b176843d1fef0069cb796064a6df1b70588b781e8780cdc0fbcb1",
    "wats_sewer": "85e984e23b1eec3a2827ec99f5b7b83c046cf2da76a6d972b66d44ca1aae649e",}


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
