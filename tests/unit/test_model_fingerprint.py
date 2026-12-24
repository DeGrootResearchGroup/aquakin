"""``model_fingerprint`` reads a model through the loader's own checks."""

import pytest

from aquakin.schema.loader import model_fingerprint, shipped_model_names, shipped_model_text

#: The fingerprint of every shipped model, computed on ``main`` before
#: ``model_fingerprint`` read its YAML through ``resolve_model_data``. A
#: saved spec or study records these, so the change of route must not move
#: them. An agreed edit to a shipped model changes its entry here.
SHIPPED = {
    "adm1": "4bf769555ac221623ad92e9d7247ba323a13fe3cb433956a3b0004dc965dcfa0",
    "asm1": "1dfbec44e5555434e63bf723a2265d5b9dfb4c1112856d451cf0d8c273f5a582",
    "asm1_ammonia_limitation": "1e76fb7d73c08b60024dbcf3b5fc3fa0af9bf4cc272dd38c543a3e2716246075",
    "asm2d": "8aab6271119940c62fc9d95af3f26ba5e454cc703a24102e6dab1bd9dc221bd4",
    "asm2d_chemp": "f459e4f4d5a2f842b7080b1651247e9ee9aaf3500a542add0337e2497c09017e",
    "asm2d_tud": "4e5b1939f5fff210975c1ad2fa8ecaed7bbd8c9f662179316c3db3c624b82ab0",
    "asm3": "b0774605d1e8ad1ebbe20ef655ea5896b8b92e027b90ae6bcf5c04c81346227d",
    "asm3_2step": "2f5eb7da7cba48672831375cd3e9e9fb707926c9e4b1c71ffafd5caaae4b6d06",
    "asm3_2step_anammox": "628fa6d03cae6f2d056fc2c2002d6fb8032ed96feff463c0bb9e5b94d0d1ac93",
    "asm3_2step_comammox": "deb3d23f85ca9d8cadc6e0153f2fc37f35d8b5b8d9e6f7e8c423da85a3277f63",
    "asm3_2step_n2o": "20886f012717fe44e3f94483bafbba7a2915ee6388558b29ecb20bc3e1d8fb29",
    "asm3_2step_n2o_nhx": "2bca945648033d9e245506c6afadf14c58eb80e51a5d461dfa5c880d9c9c4fc3",
    "asm3_biop": "69abbc409bb5f4dc1f0bfdc43ae01b7b42ad91d205d71c5a3fa94c3bac978da7",
    "asmn_n2o": "62f3707ee1ce939d77574ee0bb88e42d724b6346377e2869f88f3fd5a00896f1",
    "ozone_bromate": "4eeeacf37784d512b803a6054f5de4de17c4b5faebb9dc484821ab3b0a841ea0",
    "precipitation_metal_phosphate": "ae77a4f51af97cde81026e509f0b6d842ac3f82d6126cd03372f6be501ec91da",
    "precipitation_metal_phosphate_bounded": "1daaf02f4884417fd89169d3665d5ca1f26b8d1f07f6a775db483626d88f1760",
    "precipitation_metal_phosphate_equilibrium": "86544def2c41d13b593f1fcae343def4e2e204169fe3a9cfe6205fa5e8e8003a",
    "precipitation_struvite_calcite": "130740007f884b49726dd10bc5532011cde7ca0bb4d33638f965b4e9ed274b6a",
    "uv_h2o2": "89aaf30f1c8f90fad3e90e84b66e3658e5ddc6059dc86a1ab381343aebd30a0f",
    "wats_sewer": "a7e6173e562ef454329a74ff04bbe5dec8667b959fbde6cc326e49acb0d6f55a",}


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
