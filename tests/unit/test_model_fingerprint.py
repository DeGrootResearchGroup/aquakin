"""``model_fingerprint`` reads a model through the loader's own checks."""

import pytest

from aquakin.schema.loader import model_fingerprint, shipped_model_names, shipped_model_text

#: The fingerprint of every shipped model, computed on ``main`` before
#: ``model_fingerprint`` read its YAML through ``resolve_model_data``. A
#: saved spec or study records these, so the change of route must not move
#: them. An agreed edit to a shipped model changes its entry here.
SHIPPED = {
    "adm1": "68fe99fb323de87b1da4d8bfb2ebcff5a826c993a47c583c0681620164c08ca2",
    "asm1": "1dfbec44e5555434e63bf723a2265d5b9dfb4c1112856d451cf0d8c273f5a582",
    "asm1_ammonia_limitation": "1e76fb7d73c08b60024dbcf3b5fc3fa0af9bf4cc272dd38c543a3e2716246075",
    "asm2d": "4a44e0232b1721d952df05a898f6e91fd668cb4ecbaee065414cdb1a62d45b30",
    "asm2d_chemp": "5768307a3c012396035325c836fb63911476f7beb80bdf5d64920069a7ba419c",
    "asm2d_tud": "6b7640ab0f41cd828ab284671066335ef07246b821fc3f2ea208bb3a4112e7e1",
    "asm3": "51f3c36682bd8b8a43dddf0c71bb1217ad2298d26960569d017c0c13b9fe395f",
    "asm3_2step": "7c983d3f98237e5cd3777184816f5c4571cd5276d74825457cc5f79a6a7c1e46",
    "asm3_2step_anammox": "21aa11881725aba4987799f3f3f885a5eccc1e23224b4e3e937b48593658039a",
    "asm3_2step_comammox": "ad2b4c64bde6edc1c94b85a9b45b991c4d41f3e1075e17311a472c3257b2215f",
    "asm3_2step_n2o": "aaccb0e43058cd9e7439a87ba8f4baf55d3831b593f736823b59f741ad1ab044",
    "asm3_2step_n2o_nhx": "9ed7dbb0fc07447c9b81a23f5f7efbd241f572fef3459bd04b19ad5040615a97",
    "asm3_biop": "564e01da369d93253910b75c5d47a3a9d93073ac9b5b8126b93e7fedcd7bc0d6",
    "asmn_n2o": "f17f7a61b528b35e110cabcb18ac731b82e966538a0c159243b663b7101d4c39",
    "ozone_bromate": "6c2432dbdb0dfd2e1bb9ed8929eb4f0044b721873a63b578ef8bb69ce447567a",
    "precipitation_metal_phosphate": "9ce8aaf343c7ccb7755dc20d7dcbf24b2f7b1ccdf32301950978f5687e4c9702",
    "precipitation_metal_phosphate_bounded": "cf4320fce3c390f6d6447a1fba908984e2801356e03204baf05698c061525e86",
    "precipitation_metal_phosphate_equilibrium": "f2f5b40c5897b28f136a4af050f73947c81fd0138faba8dae565966f59f8a1ab",
    "precipitation_struvite_calcite": "cbbffc6eba950247821eeb89841088dca17f4323419bba7c425b5a133f3279c5",
    "uv_h2o2": "477f011b6d3b176843d1fef0069cb796064a6df1b70588b781e8780cdc0fbcb1",
    "wats_sewer": "0acadbec64c061ba32252db086657fcd695776e8bb5faacb2ac4e22186b3b686",}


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
