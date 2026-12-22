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
    "asm2d": "880719c3c85b8318d8fd4e32c35ff7dc6dbd89d13d61ede2ba5fac0df990698f",
    "asm2d_chemp": "d14bcc1516d5c9068681374bf204243bdd3f72af8331b3a7dad7c3814b8cd9f4",
    "asm2d_tud": "6550f774be5b8fbb7ac706db726a9e7ee1d7a9cb90e554efae949120da1ca20e",
    "asm3": "b0774605d1e8ad1ebbe20ef655ea5896b8b92e027b90ae6bcf5c04c81346227d",
    "asm3_2step": "2f5eb7da7cba48672831375cd3e9e9fb707926c9e4b1c71ffafd5caaae4b6d06",
    "asm3_2step_anammox": "4745e1da7459f5b402e5b12f0cc905a07ba08ad5bb6f1732f8c0d0bfcc64c647",
    "asm3_2step_comammox": "deb3d23f85ca9d8cadc6e0153f2fc37f35d8b5b8d9e6f7e8c423da85a3277f63",
    "asm3_2step_n2o": "cc19b8557fcb41f7094e8a2818c32b076a9e826520c91d90dbcd5cc031404395",
    "asm3_2step_n2o_nhx": "c54d7f2030e7b5edca1eb915404163a694946744d694f19affda7d5e5997b264",
    "asm3_biop": "32f0258a04542a1adefb873054152a4702260c54fa03be750691a0a58eea1d34",
    "asmn_n2o": "f17f7a61b528b35e110cabcb18ac731b82e966538a0c159243b663b7101d4c39",
    "ozone_bromate": "a1e83a25d6a3586c353fa6aeec7eb8aed5d0d0cbaabb38f80a3462486a363892",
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
