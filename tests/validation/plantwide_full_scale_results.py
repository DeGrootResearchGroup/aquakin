"""The recorded results of every full-scale run of ``plantwide_bio_p`` (issue
#1824, step 2), on the inputs and rules of ``plantwide_full_scale``.

Per plant and run: the waste flow (m3/d) that holds the solids, then the counted
quantities in the order of ``BANDS`` (g/m3), then the final phosphate (g P/m3).
``test_plantwide_bio_p_full_scale.py`` reruns the main case from the first start;
``plantwide_full_scale.run_main`` and ``run_range_end`` rerun the rest. No run
failed to solve.
"""

from tests.validation.holten_plant import AUTHORS_SIMULATION, MEASURED_TOTALS
from tests.validation.plantwide_full_scale import BANDS, FINAL_P

RECORDED = {
    "Hardenberg": {
        "main, nitrifying": (197.6, 27.535, 5.7148, 6.2927, 1.753, 7.1541, 162.3, 7.1541, 291.98, 8454, 0.52202),
        "main, not nitrifying": (197.6, 27.535, 5.7148, 6.2927, 1.753, 7.1541, 162.3, 7.1541, 291.98, 8454, 0.52202),
        "main, nitrifying, almost no GAOs": (197.6, 27.535, 5.7148, 6.2927, 1.753, 7.1541, 162.3, 7.1541, 291.98, 8454, 0.52202),
        "main, nitrifying, GAO-rich": (197.6, 27.535, 5.715, 6.2927, 1.753, 7.1541, 162.31, 7.1541, 291.99, 8454.4, 0.52228),
        "published constants": (205.3, 24.169, 9.13, 6.5323, 1.5897, 5.0617, 150.72, 5.0617, 270.6, 8446.9, 0.85217),
        "pH 6.8": (198.0, 26.226, 5.2831, 6.2831, 1.7451, 7.1446, 163.93, 7.1446, 294.98, 8453.6, 0.41547),
        "pH 7.5": (196.8, 30.827, 6.7212, 6.3068, 1.737, 7.1427, 159.13, 7.1427, 286.13, 8455, 0.72992),
        "propionate 0.13": (197.5, 27.672, 5.7267, 6.2957, 1.7357, 7.1394, 161.92, 7.1394, 291.27, 8454.2, 0.54958),
        "propionate 0.19": (197.8, 27.401, 5.7037, 6.2897, 1.7698, 7.1683, 162.69, 7.1683, 292.7, 8453.8, 0.49445),
        "17 C": (199.1, 27.081, 5.4494, 6.2941, 1.8316, 7.2237, 164.26, 7.2237, 295.6, 8452.7, 0.3499),
        "20 C": (192.2, 29.493, 6.9522, 6.265, 1.3622, 6.7919, 153.49, 6.7919, 275.71, 8460.3, 1.2296),
        "own organic P": (197.6, 28.754, 7.244, 6.3125, 1.8271, 7.2263, 186.86, 7.2263, 334.87, 8454.2, 2.2091),
    },
    "Holten": {
        "main, nitrifying": (97.8, 42.276, 37.327, 43.197, 36.625, 42.209, 0.020337, 0.050079, 0.0037297),
        "main, not nitrifying": (97.8, 42.276, 37.327, 43.197, 36.625, 42.209, 0.020337, 0.050079, 0.0037297),
        "main, nitrifying, almost no GAOs": (97.8, 42.276, 37.327, 43.197, 36.625, 42.209, 0.020337, 0.050079, 0.0037297),
        "main, nitrifying, GAO-rich": (97.8, 42.276, 37.327, 43.197, 36.625, 42.209, 0.020337, 0.050079, 0.0037297),
        "published constants": (96.3, 41.912, 36.994, 43.387, 31.091, 42.007, 0.029769, 0.0037437, 0.00047826),
        "pH 6.8": (98.3, 42.28, 37.272, 43.205, 35.761, 42.229, 0.020147, 0.047591, 0.0037125),
        "pH 7.0": (97.3, 42.272, 37.382, 43.187, 37.489, 42.189, 0.020529, 0.052805, 0.0037467),
        "propionate 0.10": (98.1, 42.25, 37.242, 43.158, 36.165, 42.157, 0.020658, 0.053027, 0.0037786),
        "10 C": (101.2, 42.252, 36.68, 43.143, 35.886, 42.297, 0.024626, 0.040536, 0.0044272),
        "14 C": (94.0, 42.301, 38.057, 43.254, 37.422, 42.112, 0.017184, 0.061887, 0.0031938),
        "low organic P": (97.8, 42.23, 41.815, 43.13, 37.193, 42.084, 0.020963, 0.045762, 0.0037326),
    },
}

#: Holten's main case on the two influents added on 2026-12-24, **after** a fault in
#: the shared influent was found (issue #1840; ``holten_plant.INFLUENT_CASES``) and
#: so after the runs above, from the first start, in the same order of values.
#: They add to the pre-registered verdict and do not replace it.
#: ``full_scale_diagnosis.solve_level`` reruns them.
CORRECTED_HOLTEN = {
    MEASURED_TOTALS: {
        "own constants": (97.9, 47.818, 44.582, 46.569, 37.538, 44.787, 0.021359, 0.043094, 0.0037273),
        "published constants": (96.8, 48.236, 40.031, 46.883, 31.977, 44.66, 0.041462, 0.0058236, 0.00063544),
    },
    AUTHORS_SIMULATION: {
        "own constants": (97.9, 54.408, 57.941, 54.403, 38.9, 52.697, 0.028587, 0.51182, 0.0042242),
        "published constants": (100.5, 55.482, 42.107, 56.32, 31.913, 54.534, 0.2337, 0.025002, 0.0013892),
    },
}

#: The run at the papers' own constants: reported, never judged.
PUBLISHED_RUN = "published constants"


def recorded(plant_name, run):
    """A recorded run's ``{(zone, variable): value}``."""
    return _named(plant_name, RECORDED[plant_name][run])


def corrected(influent, run):
    """A run of ``CORRECTED_HOLTEN``, as ``recorded``."""
    return _named("Holten", CORRECTED_HOLTEN[influent][run])


def _named(plant_name, values):
    keys = [*BANDS[plant_name], FINAL_P[plant_name]]
    return dict(zip(keys, values[1:], strict=True))


def judged(plant_name):
    """The recorded runs that count towards the verdict (rule 2)."""
    return [recorded(plant_name, run) for run in RECORDED[plant_name] if run != PUBLISHED_RUN]
