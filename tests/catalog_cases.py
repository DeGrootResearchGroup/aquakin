"""Settings that build each unit kind of the catalogue, shared by the tests that
need a valid unit of every kind (the catalogue's own tests, the spec round trip)."""

from pathlib import Path

T = {"T": 293.15}


# Project models some kinds need: no shipped model declares dissolved gases yet,
# so the headspace digester is built on the plant-wide example model.
MODEL_FILES = {
    "plantwide_core": str(
        Path(__file__).parents[1] / "examples" / "plantwide" / "models" / "plantwide_core.yaml"
    )
}

# A logged signal for the recorded-signal kind, given by absolute path as a
# spec read from no file must.
SIGNAL_RECORD = str(Path(__file__).parent / "fixtures" / "signal_record.csv")

# Settings that build each kind from the front end (required values filled in).
BUILDABLE = {
    "cstr": {"model": "asm1", "volume": 1000.0, "conditions": T},
    "activated_sludge_tank": {
        "model": "asm1",
        "conditions": T,
        "zones": [
            {"name": "anox", "volume": 1000.0},
            {"name": "aer", "volume": 2000.0, "aerated": True, "kla": 240.0},
        ],
        "internal_recycle": 3000.0,
    },
    "mbr": {"model": "asm1", "volume": 1000.0, "conditions": T},
    "ifas": {
        "model": "asm1",
        "volume": 1000.0,
        "conditions": T,
        "specific_surface_area": 500.0,
        "fill_fraction": 0.5,
        "biofilm_thickness": 1e-4,
    },
    "digester": {"model": "adm1", "volume": 3400.0, "conditions": {"T": 308.15, "T_ref": 298.15}},
    "headspace_digester": {
        "model": "plantwide_core",
        "volume": 3400.0,
        "conditions": {"T": 308.15, "pH": 7.1},
    },
    "clarifier": {"model": "asm1", "area": 1500.0, "height": 4.0, "underflow_Q": 18000.0},
    "primary_clarifier": {"model": "asm1", "volume": 900.0},
    "ideal_clarifier": {"model": "asm1", "underflow_Q": 18000.0},
    "thickener": {"model": "asm1", "target_tss_percent": 7.0},
    "mixer": {"model": "asm1"},
    # A spec gives a splitter's ratios and flows: the catalogue's placement
    # defaults are not read from a spec (#1340).
    "splitter": {"model": "asm1", "output_port_ratios": {"out1": 0.5, "out2": 0.5}},
    "setpoint_splitter": {"model": "asm1", "output_port_flows": {"set": 0.0}},
    "threshold_splitter": {"model": "asm1", "threshold": 1000.0},
    "delay": {"model": "asm1", "tau": 0.01},
    "storage": {"model": "asm1", "volume": 100.0},
    "uv": {"model": "asm1", "volume": 10.0, "intensity": 1.0, "d10": 5.0},
    "chlorine_contact": {"model": "asm1", "volume": 10.0, "dose": 5.0, "ct_per_log": 10.0},
    "pi_controller": {
        "model": "asm1",
        "measured_species": "SO",
        "setpoint": 2.0,
        "Kp": 1.0,
        "Ti": 0.1,
        "Tt": 0.05,
        "offset": 0.0,
        "out_min": 0.0,
        "out_max": 360.0,
        "signal_name": "kla",
    },
    "expression_controller": {
        "model": "asm1",
        "signal_name": "kla",
        "law": "clip(offset + Kp*([SNH] - sp), 0, 240)",
        "constants": {"Kp": 40.0, "sp": 1.0, "offset": 120.0},
    },
    "sensor": {"model": "asm1", "measured": "SNO", "signal_name": "no3", "tau": 0.001, "order": 8},
    "recorded_signal": {"signal_name": "kla_log", "record": SIGNAL_RECORD},
    "influent": {"model": "asm1", "Q": 18000.0, "composition": {"SS": 69.5}},
    "sbr": {
        "model": "asm1",
        "conditions": T,
        "phases": [
            {"name": "fill", "duration": 0.1, "feed": True},
            {"name": "decant", "duration": 0.1, "decant": True},
        ],
        "full_volume": 100.0,
        "feed_flow": 1.0,
        "decant_flow": 1.0,
        "settling": {"kind": "interface", "v_settle": 1.0, "area": 10.0},
        "feed": "batch",
    },
}
