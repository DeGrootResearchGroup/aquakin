"""``model_fingerprint`` reads a model through the loader's own checks."""

import pytest

from aquakin.schema.loader import model_fingerprint, shipped_model_names, shipped_model_text

#: The fingerprint of every shipped model, computed on ``main`` before
#: ``model_fingerprint`` read its YAML through ``resolve_model_data``. A
#: saved spec or study records these, so the change of route must not move
#: them. An agreed edit to a shipped model changes its entry here.
SHIPPED = {
    "adm1": "d582d93bb49c236be0f9ea02c4a32a8310677f0c42cde1e46ff0aa0d996ce6de",
    "asm1": "7e6c821830e5c3891d173726709b1cff5255486264fcfe9cd78898afd884a47d",
    "asm1_ammonia_limitation": "a700412aefe1269e7ac0c7c9a20819e5fc11b1e23a3972529f3665cbb44cd51b",
    "asm2d": "100fe3862481c06d8ed5fc0e27024a5a129837a07b299aa3ffb6d1d4c233aa84",
    "asm2d_chemp": "d3f9153a8cdcc6abe99af220a90f01a623cd18a9806ca29c6c9a072c7aed0c55",
    "asm2d_tud": "7bf743a613e11a80bcca2c68984b09c6eeaa81b19ece1936ed9d6071dec86b5d",
    "asm3": "167535d8a2efd67220765f4eea4d31edbaff81de5e4e171e376e3392fa7d64fc",
    "asm3_2step": "4e0b511e1ddbd0a769df3c1615985f146cb491ba2157681dee78ed093aa8eb33",
    "asm3_2step_anammox": "55ba0f0b87246f163ca47c079e85c80e34119ce15a4c9c6153974b98b35e2d5b",
    "asm3_2step_comammox": "a788ce5f9f9d053930ea58b7414c7bd77496f8a8c6bec03035a876d7026b6f77",
    "asm3_2step_n2o": "a99bae4c5b72ae2238cce94fc33d182f55ca3b053cb5690e989d6994f0237e4f",
    "asm3_2step_n2o_nhx": "3dfe9e200892f4ca0acbbe3763b1f6fefb9ee38648497c1c3818c802fc3699c9",
    "asm3_biop": "e8f73a96b554e196c160029c1d56e1abd0cc334e843659c6a9a762dc14fc28cb",
    "asmn_n2o": "d129dc7f55a11b928f7037cf6b4289c4921e840160d81371636fc8e75b0aef19",
    "ozone_bromate": "9ec47031e65599610356aa96654c8b30585095a0266cbe9099c0d044c188e104",
    "precipitation_metal_phosphate": "c2448c4ad54801f2c62d6789a1e14aaf51181c57ebc182abe2ecd0c59acda942",
    "precipitation_metal_phosphate_bounded": "1ebc3f3892bcf4e49dedc00d446005743ceb2cbee3d8bc110a5be9c07c2c739b",
    "precipitation_metal_phosphate_equilibrium": "5a9c602bc1baa158966e78fe0e7bdc28992e8d9ea54235f7300e38b3dfd4a377",
    "precipitation_struvite_calcite": "17e13cea8d184b3ee7222dea110c551e0cdcf7962b92472c821091aa64f8571f",
    "uv_h2o2": "fd7c7d11a444374c008457e5395f7c5c70022774c1fadb2776466caffae62659",
    "wats_sewer": "89b6fd4ea45aab90ed2238e04b181e507159f3dda5b950d2cc68b51fef54ca8f",}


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
