"""The recorded results of every full-scale run of ``plantwide_bio_p`` (issue
#1824, step 2), on the inputs and rules of ``plantwide_full_scale``.

Per plant and run: the waste flow (m3/d) that holds the solids, then the counted
quantities in the order of ``BANDS`` (g/m3), then the final phosphate (g P/m3).
``RECORDED`` is the first, pre-registered set, which the verdicts rest on;
``RERUN_INERT_N`` is the level as it is now, to which
``test_plantwide_bio_p_full_scale.py`` holds the main case from the first start;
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

#: Every run again with 0.04 g N/g COD in the level's inert solids (``XI``), which held
#: 0.02 in ``RECORDED``: the content was raised on 2026-12-25, on measured sludge
#: nitrogen from elsewhere. **Post hoc**: they stand beside ``RECORDED``, whose verdict
#: is the pre-registered one, and are what the level gives now.
RERUN_INERT_N = {
    "Hardenberg": {
        "main, nitrifying": (197.6, 27.733, 5.7606, 6.2835, 1.6699, 7.0178, 163.38, 7.0178, 293.96, 8454, 0.46466),
        "main, not nitrifying": (197.6, 27.733, 5.7606, 6.2835, 1.6699, 7.0178, 163.38, 7.0178, 293.96, 8454, 0.46466),
        "main, nitrifying, almost no GAOs": (197.6, 27.733, 5.7606, 6.2835, 1.6699, 7.0178, 163.38, 7.0178, 293.96, 8454, 0.46466),
        "main, nitrifying, GAO-rich": (197.6, 27.733, 5.7608, 6.2835, 1.6699, 7.0178, 163.38, 7.0178, 293.97, 8454.4, 0.46492),
        "published constants": (205.4, 24.264, 9.1732, 6.5193, 1.5358, 4.9509, 151.22, 4.9509, 271.52, 8446.9, 0.82172),
        "pH 6.8": (198.0, 26.429, 5.3285, 6.273, 1.6559, 7.0019, 165.03, 7.0019, 297.01, 8453.7, 0.3565),
        "pH 7.5": (196.8, 31.031, 6.7745, 6.2985, 1.6606, 7.0133, 160.16, 7.0133, 288.03, 8455, 0.67531),
        "propionate 0.13": (197.4, 27.868, 5.772, 6.2866, 1.6541, 7.0047, 162.99, 7.0047, 293.25, 8454.1, 0.49214),
        "propionate 0.19": (197.7, 27.601, 5.75, 6.2803, 1.6851, 7.0303, 163.76, 7.0303, 294.67, 8453.9, 0.43718),
        "17 C": (199.0, 27.326, 5.503, 6.2834, 1.7306, 7.0684, 165.44, 7.0684, 297.77, 8452.8, 0.28693),
        "20 C": (192.2, 29.618, 7.0024, 6.2566, 1.3053, 6.6821, 154.3, 6.6821, 277.21, 8460.3, 1.1863),
        "own organic P": (197.6, 28.929, 7.2798, 6.3052, 1.7523, 7.0985, 187.92, 7.0985, 336.82, 8454.2, 2.1532),
    },
    "Holten": {
        "main, nitrifying": (97.8, 40.445, 37.326, 41.315, 36.627, 40.312, 0.020334, 0.049584, 0.0037303),
        "main, not nitrifying": (97.8, 40.445, 37.326, 41.315, 36.627, 40.312, 0.020334, 0.049584, 0.0037303),
        "main, nitrifying, almost no GAOs": (97.8, 40.445, 37.326, 41.315, 36.627, 40.312, 0.020334, 0.049584, 0.0037303),
        "main, nitrifying, GAO-rich": (97.8, 40.445, 37.326, 41.315, 36.627, 40.312, 0.020334, 0.049584, 0.0037303),
        "published constants": (96.3, 40.099, 36.988, 41.534, 31.088, 40.142, 0.029776, 0.003738, 0.0004784),
        "pH 6.8": (98.3, 40.449, 37.271, 41.324, 35.763, 40.332, 0.020144, 0.047138, 0.0037129),
        "pH 7.0": (97.3, 40.441, 37.381, 41.306, 37.491, 40.292, 0.020526, 0.052261, 0.0037474),
        "propionate 0.10": (98.1, 40.419, 37.241, 41.277, 36.167, 40.26, 0.020655, 0.052481, 0.0037793),
        "10 C": (101.2, 40.427, 36.679, 41.271, 35.887, 40.411, 0.024623, 0.040209, 0.0044272),
        "14 C": (94.0, 40.463, 38.056, 41.363, 37.425, 40.204, 0.017181, 0.061143, 0.0031948),
        "low organic P": (97.8, 40.398, 41.814, 41.248, 37.195, 40.187, 0.02096, 0.045331, 0.003733),
    },
}

#: ``CORRECTED_HOLTEN``'s runs on the authors' influent, likewise at 0.04 g N/g COD. That
#: influent carries the organics' N on top of ammonium 51, so it now brings 66.65 g
#: N/m3 instead of 64.93. The authors' own model has its own inert content, so this is
#: no closer to what they simulated, only consistent with the level. The measured
#: totals give the organics no N, so their runs do not depend on the content.
RERUN_AUTHORS_SIMULATION = {
    "own constants": (97.9, 54.293, 57.941, 54.235, 38.901, 52.512, 0.028587, 0.51118, 0.0042248),
    "published constants": (100.5, 55.343, 42.106, 56.121, 31.913, 54.317, 0.23371, 0.024993, 0.0013892),
}

#: The run at the papers' own constants: reported, never judged.
PUBLISHED_RUN = "published constants"


def recorded(plant_name, run, runs=RECORDED):
    """A recorded run's ``{(zone, variable): value}``, from ``RECORDED`` or
    ``RERUN_INERT_N``."""
    return _named(plant_name, runs[plant_name][run])


def corrected(influent, run):
    """A run of ``CORRECTED_HOLTEN``, as ``recorded``."""
    return _named("Holten", CORRECTED_HOLTEN[influent][run])


def rerun_on_the_authors_influent(run):
    """A run of ``RERUN_AUTHORS_SIMULATION``, as ``recorded``."""
    return _named("Holten", RERUN_AUTHORS_SIMULATION[run])


def _named(plant_name, values):
    keys = [*BANDS[plant_name], FINAL_P[plant_name]]
    return dict(zip(keys, values[1:], strict=True))


def judged(plant_name, runs=RECORDED):
    """The runs that count towards the verdict (rule 2)."""
    return [recorded(plant_name, run, runs) for run in runs[plant_name] if run != PUBLISHED_RUN]
