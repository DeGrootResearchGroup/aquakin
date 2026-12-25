"""The constants of the TUD model as van Veldhuizen et al. (1999) published it,
mapped onto the shipped ``asm2d_tud`` (Meijer 2004).

The full-scale validations at Holten (van Veldhuizen et al. 1999) and
Hardenberg (Meijer et al. 2001) ran this published set, with the plant's own
calibrated values on top. A run "with the authors' constants" sets every
constant of that set that has a counterpart in the shipped equations, not only
the calibrated ones. The set is the shipped parameter set
``van_veldhuizen_1999``, whose file says where each value is from and which
constants of the paper the model has no place for.

The runs read every constant at 20 degC. The set gives the poly-P rate at 12
degC, but each run puts the plant's own value of it on top.
"""

import functools
import math

import aquakin
from tests.helpers import published_set as shipped_set
from tests.helpers import published_values


def published_set():
    """The shipped parameters the paper's set gives."""
    return published_values("asm2d_tud", "van_veldhuizen_1999")


#: The paper's temperature coefficients where they differ from the shipped ones,
#: as theta in ``k(T) = k20 * theta**(T - 20 degC)``. van Veldhuizen et al.
#: (1999, p. 3461) write ``r_T = r_293 exp(theta (T - 293))``: "temperature
#: coefficients for the PAO kinetics are taken the same as for heterotrophic
#: growth, i.e. theta = 0.069", and "the affinity constants are considered to be
#: independent of temperature". The shipped model gives the PAO rates Meijer's
#: (2004) coefficients and K_X a coefficient of -0.110, where ASM2 has K_X 0.10
#: at both 20 and 10 degC (STR 9, Table 4.3). The other ASM2 rates (q_h, mu_H,
#: q_fe, b_H, mu_AUT, b_AUT) carry ASM2's 20 and 10 degC values in the shipped
#: model already. ``qAc_NO`` has no 1999 counterpart and keeps its coefficient.
PUBLISHED_THETA = {
    name: v.theta
    for name, v in shipped_set("asm2d_tud", "van_veldhuizen_1999").values.items()
    if v.theta is not None
}


@functools.cache
def _shipped_theta():
    """The shipped model's temperature coefficient of each corrected constant."""
    model = aquakin.load_model("asm2d_tud")
    names = {index: name for name, index in model.param_index.items()}
    return {names[int(i)]: math.exp(float(ln_theta)) for i, ln_theta, _, _ in model.temperature_corrections}


def at_published_temperature(values, temperature_c, *, given_at_temperature=()):
    """
    ``values`` with the paper's temperature dependence at ``temperature_c``.

    The shipped model corrects each constant with its own coefficient. Each
    constant of ``PUBLISHED_THETA`` is rescaled so that, corrected that way, it
    takes at ``temperature_c`` the value the paper's coefficient gives its
    20 degC value: ``k20 * (theta_paper / theta_shipped)**(T - 20)``.

    Parameters
    ----------
    values : dict
        Constants at 20 degC, holding every constant of ``PUBLISHED_THETA``
        that is not in ``given_at_temperature``.
    temperature_c : float
        The plant's temperature (degC).
    given_at_temperature : tuple of str
        Constants the paper gives at the plant's temperature, already carried
        to 20 degC with the shipped coefficient: their value at
        ``temperature_c`` is the paper's whatever the coefficient, so they are
        left as they are.

    Returns
    -------
    dict
    """
    shipped = _shipped_theta()
    out = dict(values)
    for name, theta in PUBLISHED_THETA.items():
        if name not in given_at_temperature:
            out[name] = out[name] * (theta / shipped[name]) ** (temperature_c - 20.0)
    return out
