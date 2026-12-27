"""What a sensor on a plant stream measures, as a linear map of the stream.

A plant observable (:class:`~aquakin.plant.calibrate.PlantObservable`) reads
*channels* of a stream. Each channel is a weighted sum of the stream's species
concentrations plus multiples of its flow and temperature, so every measurement
a calibration, a Fisher information or a sensor ranking uses is linear in the
stream and differentiable in the plant state and parameters. The channels are
meant to correspond to what a laboratory or an online sensor measures:

- a **species** name of the stream's model (that concentration);
- ``"Q"``: the stream's flow; ``"T"``: its temperature (the stream must carry
  one, i.e. an influent with a temperature);
- ``"COD"``: total COD, as a COD test measures it: electron acceptors
  (dissolved oxygen, nitrate) count none, nor do the species a model declares
  ``dissolved_gas`` (ADM1's hydrogen and methane);
- ``"TKN"``: total Kjeldahl nitrogen, ammonium plus organic nitrogen;
- ``"NOx"``: nitrate plus nitrite nitrogen;
- ``"TN"``: total nitrogen, ``TKN + NOx``. Dissolved nitrogen gas, nitrous oxide
  and nitric oxide are in none of the nitrogen channels (a TN analysis does
  not see them);
- ``"TP"``: total phosphorus;
- ``"TSS"``: total suspended solids, from the species the model declares
  ``lumped_tss`` (ASM2d's ``XTSS``, ASM3's ``XSS``) or, for the ASM1 family,
  the benchmark convention
  ``0.75 × (XS + XI + XB_H + XB_A + XP)``;
- a :class:`Measure`: any other weighted sum (a custom TSS factor, BOD₅, ...);
- a **measure expression**, the same weighted sum written as text --
  ``"BOD5 = 0.65*[SS] + 0.65*[XS]"`` -- so a custom channel can be given in a
  study file or typed into the flowsheet editor. Species go in brackets, the
  measurements above are named bare, and the combination must stay linear (see
  :func:`parse_measure`).

COD, TKN, NOx, TN and TP come from the model's composition table
(:func:`aquakin.composition_table`), in g/m³. Their weights depend on
composition parameters such as ``i_XB``; a :class:`MeasureMap` carries the
weights at the model's defaults and their dependence on those parameters (exact
for the content fractions, which enter affinely; linearized at the defaults
otherwise), so a channel follows the parameters a run uses, and a fit of
``i_XB`` sees total nitrogen move with it. Gas-phase states (a digester's
``S_gas_*`` headspace) are in no measurement, and a species declared
``dissolved_gas`` (dissolved hydrogen and methane) is not in COD (it leaves a
sample before its COD is measured).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.core.lexer import located
from aquakin.core.precedence import PrecedenceParser

__all__ = [
    "KEYWORDS",
    "Measure",
    "MeasureMap",
    "MeasureSyntaxError",
    "channel_name",
    "channel_unit",
    "composition_expression",
    "measure_map",
    "parse_measure",
    "weights_at",
]

#: The channel names that are measurements rather than species.
KEYWORDS = ("Q", "T", "COD", "TKN", "NOx", "TN", "TP", "TSS")
#: The channels read from a model's composition.
COMPOSITION_CHANNELS = ("COD", "TKN", "NOx", "TN", "TP")


@dataclass(frozen=True)
class Measure:
    """A custom measured channel: a weighted sum of species plus flow and temperature.

    Parameters
    ----------
    name : str
        A label for the channel (used in messages).
    weights : mapping of str to float, optional
        Weight per species of the stream's model; species not listed weigh 0.
    keywords : mapping of str to float, optional
        Weight per measurement of :data:`KEYWORDS` -- so a channel can be built
        on ``COD``, ``TN``, ``TSS``, ... rather than on species alone (soluble
        COD, a BOD estimated from COD). Their own weights follow the model's
        composition parameters, so a custom channel built on ``TN`` moves with a
        fitted ``i_XB`` exactly as ``TN`` itself does.
    flow : float, optional
        Weight of the stream's flow.
    temperature : float, optional
        Weight of the stream's temperature.

    Examples
    --------
    >>> bod5 = Measure("BOD5", {"SS": 0.65, "XS": 0.65})
    >>> PlantObservable("effluent", ("SNH", bod5))
    >>> particulate = {"XI": -1.0, "XS": -1.0, "XB_H": -1.0, "XB_A": -1.0, "XP": -1.0}
    >>> soluble_cod = Measure("sCOD", particulate, keywords={"COD": 1.0})

    See Also
    --------
    parse_measure : the same measure written as text, ``"BOD5 = 0.65*[SS] + 0.65*[XS]"``.
    """

    name: str
    weights: Mapping[str, float] = field(default_factory=dict)
    keywords: Mapping[str, float] = field(default_factory=dict)
    flow: float = 0.0
    temperature: float = 0.0

    def __post_init__(self):
        # Stored as sorted pairs so the measure is hashable like the rest of an observable.
        object.__setattr__(self, "weights", tuple(sorted(dict(self.weights).items())))
        object.__setattr__(self, "keywords", tuple(sorted(dict(self.keywords).items())))
        for keyword, _ in self.keywords:
            if keyword not in KEYWORDS:
                hint = did_you_mean(keyword, list(KEYWORDS))
                raise ValueError(
                    f"measure '{self.name}' weighs '{keyword}', which is not one of "
                    f"{KEYWORDS}; a species goes in weights=.{hint}"
                )


@dataclass(frozen=True)
class MeasureMap:
    """The linear map from a stream to its measured channels.

    A stream with concentrations ``C``, flow ``Q`` and temperature ``T`` measures
    ``C @ W(θ) + Q * q + T * t``, where ``W(θ) = W + Σ_i (θ_i - θ0_i) dW[i]`` over
    the model parameters ``params`` the weights depend on (exact when the
    dependence is affine, as for every content fraction).

    Attributes
    ----------
    W : numpy.ndarray
        Species weights at the model's default parameters, ``(n_species, k)``.
    q, t : numpy.ndarray
        Flow and temperature weights, ``(k,)``.
    params : tuple of str
        The model's parameter names the weights depend on.
    theta0 : numpy.ndarray
        Their default values, ``(P,)``.
    dW : numpy.ndarray
        ``dW/dθ`` for each, ``(P, n_species, k)``.
    """

    W: np.ndarray
    q: np.ndarray
    t: np.ndarray
    params: tuple[str, ...]
    theta0: np.ndarray
    dW: np.ndarray

    @property
    def uses_temperature(self) -> bool:
        """Whether a channel reads the stream's temperature."""
        return bool(np.any(self.t))


def weights_at(W, idx, theta0, dW, p):
    """A channel map's species weights at the parameter vector ``p``.

    ``W(p) = W + Σ_i (p[idx_i] - theta0_i) dW[i]``, the weights of a
    :class:`MeasureMap` moved to the composition parameters a run uses (exact
    for the affine dependence of every content fraction). Traceable, so a
    measured channel inside a solve follows a parameter being differentiated.

    Parameters
    ----------
    W : array, shape (n_species, k)
        The weights at the defaults ``theta0``.
    idx : numpy.ndarray of int, shape (P,)
        Where each parameter the weights depend on sits in ``p``.
    theta0 : array, shape (P,)
        Their default values.
    dW : array, shape (P, n_species, k)
        ``dW/dθ`` for each.
    p : array
        The parameter vector ``idx`` indexes.

    Returns
    -------
    jnp.ndarray, shape (n_species, k)
    """
    if idx.size == 0:
        return W
    return W + jnp.tensordot(jnp.asarray(p)[idx] - theta0, dW, axes=1)


# ---------------------------------------------------------------------------
# Measure expressions
# ---------------------------------------------------------------------------


class MeasureSyntaxError(ValueError):
    """Raised when a measure expression cannot be read.

    A :class:`ValueError`, so a caller that validates user input with a plain
    ``except ValueError`` keeps working.
    """


_NAME = re.compile(r"[A-Za-z_]\w*\Z")


@dataclass
class _Terms:
    """A combination being built: its species, measurement and constant parts."""

    species: dict[str, float] = field(default_factory=dict)
    keywords: dict[str, float] = field(default_factory=dict)
    constant: float = 0.0

    @property
    def measured(self) -> bool:
        """Whether anything of the stream is read (so the terms are not a number)."""
        return bool(self.species or self.keywords)

    def scaled(self, factor: float) -> _Terms:
        return _Terms(
            {s: w * factor for s, w in self.species.items()},
            {k: w * factor for k, w in self.keywords.items()},
            self.constant * factor,
        )

    def added(self, other: _Terms, sign: float) -> _Terms:
        out = _Terms(dict(self.species), dict(self.keywords), self.constant + sign * other.constant)
        for part, source in ((out.species, other.species), (out.keywords, other.keywords)):
            for key, weight in source.items():
                part[key] = part.get(key, 0.0) + sign * weight
        return out


class _ExpressionParser(PrecedenceParser):
    """The affine arithmetic of a weighted sum, evaluating to :class:`_Terms`.

    The precedence is the shared one; the leaves and the restrictions are this
    language's own. A product needs one side to be a plain number and a divisor
    must be one, and a power is refused outright, so whatever the expression
    says is **linear** in the stream -- which is what lets a channel be a column
    of the measurement matrix, and what the sensor ranking and Fisher
    information rely on.
    """

    error = MeasureSyntaxError

    def parse(self) -> _Terms:
        if self.peek().kind == "EOF":
            raise located(MeasureSyntaxError, "the expression is empty", self.peek().pos)
        return super().parse()

    def trailing_message(self, token) -> str:
        return f"expected '+' or '-', got {self.describe(token)} at position {token.pos}"

    # --- the affine arithmetic -------------------------------------------

    def add(self, left, right, token):
        return left.added(right, 1.0)

    def subtract(self, left, right, token):
        return left.added(right, -1.0)

    def multiply(self, left, right, token):
        if not left.measured:
            return right.scaled(left.constant)
        if not right.measured:
            return left.scaled(right.constant)
        raise located(
            MeasureSyntaxError,
            f"a measure is a weighted sum, so it cannot multiply two measured "
            f"quantities (at position {token.pos}); one side of a '*' must be a number",
            token.pos,
        )

    def divide(self, left, right, token):
        if right.measured:
            raise located(
                MeasureSyntaxError,
                f"a measure is a weighted sum, so it can only divide by a number "
                f"(at position {token.pos})",
                token.pos,
            )
        if right.constant == 0.0:
            raise located(
                MeasureSyntaxError, f"division by zero at position {token.pos}", token.pos
            )
        return left.scaled(1.0 / right.constant)

    def negate(self, operand, token):
        return operand.scaled(-1.0)

    def power(self, base, exponent, token):
        raise located(
            MeasureSyntaxError,
            f"a measure is a weighted sum, so it has no powers (at position {token.pos})",
            token.pos,
        )

    # --- its leaves -------------------------------------------------------

    def primary(self) -> _Terms:
        token = self.peek()
        if token.kind == "NUMBER":
            self.advance()
            return _Terms(constant=float(token.value))
        if token.kind == "LBRACK":
            self.advance()
            name = self.expect("IDENT").value
            self.expect("RBRACK")
            return _Terms(species={name: 1.0})
        if token.kind == "LPAREN":
            self.advance()
            terms = self.expression()
            self.expect("RPAREN")
            return terms
        if token.kind == "IDENT":
            self.advance()
            if token.value not in KEYWORDS:
                hint = did_you_mean(token.value, list(KEYWORDS))
                raise located(
                    MeasureSyntaxError,
                    f"'{token.value}' at position {token.pos} is not one of {KEYWORDS}; "
                    f"write a species in brackets, as '[{token.value}]'.{hint}",
                    token.pos,
                )
            return _Terms(keywords={token.value: 1.0})
        raise located(MeasureSyntaxError, self.expected_message_for_primary(token), token.pos)

    def expected_message_for_primary(self, token) -> str:
        return (
            f"expected a number, '[species]' or '(', got {self.describe(token)} "
            f"at position {token.pos}"
        )


def parse_measure(text: str) -> Measure:
    """Read a measure expression -- ``"name = weighted sum"`` -- as a :class:`Measure`.

    The expression names the stream's species in brackets and the measurements
    of :data:`KEYWORDS` bare, combines them with ``+``, ``-``, ``*``, ``/`` and
    brackets, and must stay **linear** in the stream: a ``*`` needs a plain
    number on one side and a ``/`` a plain number on the right. A constant term
    is refused -- a channel that reads nothing of the stream measures nothing.

    The reading is independent of any model, so an expression can be checked for
    sense when it is written (in a study file, or in the flowsheet editor) and
    the species it names resolved later, against the model of the stream it is
    read on.

    Parameters
    ----------
    text : str
        The expression, e.g. ``"BOD5 = 0.65*[SS] + 0.65*[XS]"``.

    Returns
    -------
    Measure

    Raises
    ------
    MeasureSyntaxError
        If the expression has no name, cannot be read, is not linear, or leaves
        a constant term.

    Examples
    --------
    >>> parse_measure("BOD5 = 0.65*[SS] + 0.65*[XS]")
    Measure(name='BOD5', weights=(('SS', 0.65), ('XS', 0.65)), keywords=(), flow=0.0, temperature=0.0)
    >>> parse_measure("sCOD = COD - [XI] - [XS] - [XB_H] - [XB_A] - [XP]").keywords
    (('COD', 1.0),)
    >>> parse_measure("Qm3 = Q / 1000").flow
    0.001
    """
    if not isinstance(text, str):
        raise TypeError(f"a measure expression is a string; got {text!r}")
    name, equals, body = text.partition("=")
    name = name.strip()
    if not equals:
        raise MeasureSyntaxError(
            f"a measure is written 'name = weighted sum', as "
            f"'BOD5 = 0.65*[SS] + 0.65*[XS]'; {text!r} has no '='"
        )
    if not name:
        raise MeasureSyntaxError(f"the measure in {text!r} has no name before its '='")
    if not _NAME.match(name):
        raise MeasureSyntaxError(
            f"'{name}' is not a usable channel name: a name starts with a letter or '_' and "
            f"holds only letters, digits and '_' (it becomes a column of the results)"
        )
    # The name and '=' are already taken off, so the parser is told where the
    # body starts: a position in a message points into the text the user wrote.
    terms = _ExpressionParser(body, offset=len(text) - len(body)).parse()
    terms.species = {s: w for s, w in terms.species.items() if w}
    terms.keywords = {k: w for k, w in terms.keywords.items() if w}
    if terms.constant:
        raise MeasureSyntaxError(
            f"measure '{name}' adds the constant {terms.constant:g}; a channel is a weighted "
            f"sum of what the stream carries, with no constant term"
        )
    if not terms.measured:
        raise MeasureSyntaxError(f"measure '{name}' reads nothing of the stream")
    flow = terms.keywords.pop("Q", 0.0)
    temperature = terms.keywords.pop("T", 0.0)
    return Measure(
        name,
        weights=terms.species,
        keywords=terms.keywords,
        flow=flow,
        temperature=temperature,
    )


def is_measure_expression(channel) -> bool:
    """Whether a channel is a measure expression rather than a plain name.

    An expression is told apart by its ``'='``, which no species or measurement
    name can hold.
    """
    return isinstance(channel, str) and "=" in channel


def channel_name(channel) -> str:
    """The name a channel is reported under (its results column).

    A species or measurement is its own name, a :class:`Measure` its ``name``,
    and an expression the name before its ``'='``. Cheap enough to call while
    naming columns: an expression is not parsed, only split.
    """
    if isinstance(channel, Measure):
        return channel.name
    if is_measure_expression(channel):
        return channel.split("=", 1)[0].strip()
    return channel


def as_measure(channel):
    """A measure expression as a :class:`Measure`; any other channel unchanged."""
    return parse_measure(channel) if is_measure_expression(channel) else channel


# ---------------------------------------------------------------------------
# The channel definitions
# ---------------------------------------------------------------------------


def _gas_phase(model) -> set[str]:
    return {s for s in model.species if model.species_phases[s] == "gas"}


def _nitrogen_classes(model) -> tuple[set[str], set[str]]:
    """``(NOx species, dissolved nitrogen gases)`` of a model, as its species
    declare them (``nitrogen_form``)."""
    from aquakin.utils.composition import nitrogen_forms

    forms = nitrogen_forms(model)
    nox = {s for s, form in forms.items() if form == "oxidized"}
    gases = {s for s, form in forms.items() if form == "gas"}
    return nox, gases


def _component(keyword: str) -> str:
    """The composition quantity a composition keyword sums."""
    return {"COD": "COD", "TP": "P"}.get(keyword, "N")


def _excluded_species(model, keyword: str) -> set[str]:
    """The species a composition keyword leaves out, whatever their content."""
    from aquakin.utils.composition import dissolved_gases

    excluded = set(_gas_phase(model))
    nox, gases = _nitrogen_classes(model)
    if keyword == "COD":
        excluded |= dissolved_gases(model)
    elif keyword == "TKN":
        excluded |= nox | gases
    elif keyword == "NOx":
        excluded |= set(model.species) - nox
    elif keyword == "TN":
        excluded |= gases
    return excluded


def composition_weights(model, keyword: str, params=None) -> np.ndarray:
    """A composition channel's weights: g/m³ of it per unit of each species.

    Parameters
    ----------
    model : CompiledModel
    keyword : str
        One of :data:`COMPOSITION_CHANNELS`.
    params : array-like, optional
        The model parameters the contents are read at; the defaults if omitted.

    Returns
    -------
    np.ndarray
        Shape ``(n_species,)``, each species in the unit the model declares.

    Raises
    ------
    KeyError
        If the model has no composition.
    """
    from aquakin.utils.composition import canonical_content

    try:
        w = np.asarray(
            canonical_content(
                model, _component(keyword), electron_acceptor_cod=False, params=params
            ),
            float,
        )
    except KeyError as exc:
        raise KeyError(f"no {keyword} for model '{model.name}': {exc.args[0]}") from None
    if keyword == "COD":
        w = np.maximum(w, 0.0)  # electron acceptors (oxygen, nitrate) count none
    for s in _excluded_species(model, keyword):
        w[model.species_index[s]] = 0.0
    return w


def composition_expression(model, keyword: str, *, phase: str | None = None) -> str:
    """A composition channel written in the rate-expression language, exactly.

    The channel's weight on each species is its declared content, so the text
    keeps the composition parameters (``i_XB``) as parameters: a structural
    identifiability analysis can then treat them as unknowns
    (``rational_system(model, observables={"TKN": composition_expression(model, "TKN")})``).
    It includes the species :func:`measure_map` gives the channel, with the same
    unit factors; for COD, an electron acceptor (a negative content at the
    default parameters, or a species the lab-COD convention excludes) counts
    none, as there.

    Parameters
    ----------
    model : CompiledModel
        A model that declares its species' ``composition:``.
    keyword : str
        One of ``"COD"``, ``"TKN"``, ``"NOx"``, ``"TN"``, ``"TP"``.
    phase : str, optional
        Keep only the species of this phase (``"soluble"`` for a filtered
        sample: ``composition_expression(model, "COD", phase="soluble")`` is the
        soluble COD).

    Returns
    -------
    str
        A sum of ``content*[species]`` terms, e.g. ``"[SNH] + i_XB*[XB_H]"``.

    Raises
    ------
    ValueError
        If ``keyword`` is not a composition channel, or ``phase`` is not a
        phase of the model's species.
    KeyError
        If the model declares no composition, or carries nothing the channel
        measures.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.plant.measures import composition_expression
    >>> composition_expression(aquakin.load_model("asm1"), "COD", phase="soluble")
    '[SI] + [SS]'
    """
    from aquakin.utils.composition import canonical_content

    if keyword not in COMPOSITION_CHANNELS:
        raise ValueError(
            f"'{keyword}' is not a composition channel; one of {COMPOSITION_CHANNELS}."
        )
    if phase is not None and phase not in set(model.species_phases.values()):
        raise ValueError(
            f"'{phase}' is not a phase of model '{model.name}'; its phases are "
            f"{sorted(set(model.species_phases.values()))}."
        )
    declared = model.declared_composition
    if declared is None:
        raise KeyError(
            f"model '{model.name}' declares no composition: its {keyword} has no expression "
            "in its parameters."
        )
    component = _component(keyword)
    ones = {s: {component: 1.0} for s in model.species}
    factors = canonical_content(model, component, ones)
    if keyword == "COD":
        # The channel's own weights at the defaults, which are zero on the
        # excluded species and clipped to zero on an electron acceptor, decide
        # what COD leaves out, so the expression and the channel agree.
        weights = composition_weights(model, keyword, None)
        dropped = {model.species[i] for i in np.flatnonzero(weights <= 0.0)}
    else:
        dropped = _excluded_species(model, keyword)
    terms = []
    for i, s in enumerate(model.species):
        content = declared.table[s].get(component)
        if content is None or s in dropped or phase not in (None, model.species_phases[s]):
            continue
        terms.append(_term(content, float(factors[i]), s))
    if not terms:
        raise KeyError(f"model '{model.name}' carries nothing measured as {keyword}")
    return " + ".join(terms)


def _term(content: float | str, factor: float, species: str) -> str:
    """``content*factor*[species]``, a unit weight left out and an expression
    content in parentheses."""
    weights = []
    if isinstance(content, str):
        weights.append(content if content.isidentifier() else f"({content})")
    elif content != 1:
        weights.append(repr(content))
    if factor != 1:
        weights.append(repr(factor))
    return "*".join([*weights, f"[{species}]"])


def _tss_weights(model) -> np.ndarray:
    """The ``TSS`` channel's weights: a model's TSS state, else ``tss_weights``.

    Both are the clarifiers' one TSS definition (see ``_constants.tss_weights``).
    """
    from aquakin.plant._constants import lumped_tss_state, tss_weights

    w = np.zeros(model.n_species)
    state = lumped_tss_state(model)
    if state is not None:
        w[model.species_index[state]] = 1.0
        return w
    try:
        weights = tss_weights(model)
    except ValueError as exc:
        raise KeyError(
            f"{exc.args[0]}; give its TSS as Measure('TSS', {{species: factor, ...}})"
        ) from None
    for species, factor in weights.items():
        w[model.species_index[species]] = factor
    return w


def _keyword(model, keyword: str, params) -> tuple[np.ndarray, float, float]:
    """One measurement keyword's weights, with no species/keyword ambiguity.

    A :class:`Measure` names its keywords explicitly, so unlike a bare channel
    name a keyword here is never shadowed by a species of the same name.
    """
    zero = np.zeros(model.n_species)
    if keyword == "Q":
        return zero, 1.0, 0.0
    if keyword == "T":
        return zero, 0.0, 1.0
    if keyword in COMPOSITION_CHANNELS:
        w = composition_weights(model, keyword, params)
        if not np.any(w):
            raise KeyError(f"model '{model.name}' carries nothing measured as {keyword}")
        return w, 0.0, 0.0
    # TSS, the one keyword left: Measure refuses a name that is not in
    # KEYWORDS, and test_every_keyword_has_its_own_weights fails on a keyword
    # added there without a case here.
    return _tss_weights(model), 0.0, 0.0


def _measure(model, channel: Measure, params) -> tuple[np.ndarray, float, float]:
    """A custom measure's weights: its species, plus each keyword's own weights."""
    w = np.zeros(model.n_species)
    for species, weight in channel.weights:
        if species not in model.species_index:
            hint = did_you_mean(species, list(model.species))
            raise KeyError(
                f"measure '{channel.name}' weighs '{species}', which is not a species of "
                f"model '{model.name}'.{hint}"
            )
        w[model.species_index[species]] = float(weight)
    q, t = float(channel.flow), float(channel.temperature)
    for keyword, weight in channel.keywords:
        try:
            kw, kq, kt = _keyword(model, keyword, params)
        except KeyError as exc:
            raise KeyError(
                f"measure '{channel.name}' weighs {keyword}, but {exc.args[0]}"
            ) from None
        w = w + float(weight) * kw
        q += float(weight) * kq
        t += float(weight) * kt
    return w, q, t


def _channel(model, channel, params) -> tuple[np.ndarray, float, float]:
    """One channel's species weights ``(n_species,)``, flow and temperature weights."""
    zero = np.zeros(model.n_species)
    if isinstance(channel, Measure):
        return _measure(model, channel, params)
    if not isinstance(channel, str):
        raise TypeError(
            f"a channel is a species name, one of {KEYWORDS}, or a Measure; got {channel!r}"
        )
    if channel in model.species_index:
        if channel in KEYWORDS:
            raise KeyError(
                f"'{channel}' is both a species of model '{model.name}' and a measurement "
                f"keyword; use Measure('{channel}', {{'{channel}': 1.0}}) for the species"
            )
        w = zero.copy()
        w[model.species_index[channel]] = 1.0
        return w, 0.0, 0.0
    if channel == "Q":
        return zero, 1.0, 0.0
    if channel == "T":
        return zero, 0.0, 1.0
    if channel in COMPOSITION_CHANNELS:
        w = composition_weights(model, channel, params)
        if not np.any(w):
            raise KeyError(f"model '{model.name}' carries nothing measured as {channel}")
        return w, 0.0, 0.0
    if channel == "TSS":
        return _tss_weights(model), 0.0, 0.0
    hint = did_you_mean(channel, [*model.species, *KEYWORDS])
    raise KeyError(
        f"Unknown observed channel '{channel}': neither a species of model '{model.name}' "
        f"nor one of {KEYWORDS}.{hint}"
    )


#: The unit each keyword measurement is in (``Q`` and ``TSS`` depend on the
#: plant and the model; see :func:`channel_unit`).
_KEYWORD_UNITS = {
    "T": "K",
    "COD": "g_COD/m3",
    "TKN": "g_N/m3",
    "NOx": "g_N/m3",
    "TN": "g_N/m3",
    "TP": "g_P/m3",
}


def _keyword_unit(model, keyword: str, time_unit: str | None) -> str:
    """The unit of one measurement keyword on a stream of ``model``."""
    from aquakin.plant._constants import tss_unit

    if keyword == "Q":
        return f"m3/{time_unit}" if time_unit else ""
    if keyword == "TSS":
        return tss_unit(model)
    return _KEYWORD_UNITS[keyword]


def channel_unit(model, channel, time_unit: str | None) -> str:
    """The unit a channel measures in, on a stream of ``model``.

    A species is in its declared unit; a flow in m³ per the plant's
    ``time_unit``; a temperature in kelvin; COD, TKN, NOx, TN and TP in
    canonical g/m³ of COD, N or P; TSS in its lumped species' unit or, for the
    ASM1 convention, g/m³. A :class:`Measure` or measure expression weighs its
    terms by plain numbers, so it is in the unit its terms share.

    Parameters
    ----------
    model : CompiledModel
        The stream's model.
    channel : str or Measure
        The channel.
    time_unit : str or None
        The plant's clock, which the flow is per.

    Returns
    -------
    str
        The unit; ``""`` when it is not known (a species declared without one,
        or a flow on a plant with no clock).

    Raises
    ------
    KeyError
        If the channel names no species or measurement of ``model``.
    ValueError
        If a measure adds terms in different units, so it has no single unit.
    """
    from aquakin.utils.units import conversion_factor

    channel = as_measure(channel)
    _channel(model, channel, model.default_parameters())  # the usual unknown-channel errors
    if not isinstance(channel, Measure):
        if channel in model.species_index:
            return model.species_units.get(channel, "")
        return _keyword_unit(model, channel, time_unit)
    units = [model.species_units.get(s, "") for s, w in channel.weights if w]
    units += [_keyword_unit(model, k, time_unit) for k, w in channel.keywords if w]
    units += [_keyword_unit(model, "Q", time_unit)] if channel.flow else []
    units += ["K"] if channel.temperature else []
    for unit in units[1:]:
        try:
            same = conversion_factor(unit, units[0]) == 1.0
        except ValueError:
            same = False
        if not same:
            raise ValueError(
                f"channel '{channel.name}' has no single unit: it adds terms in "
                f"{', '.join(repr(u) for u in dict.fromkeys(units))}, so its observations "
                f"cannot be converted from a declared unit."
            )
    return units[0] if units else ""


def _weights(model, channels, params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = [_channel(model, c, params) for c in channels]
    return (
        np.stack([w for w, _, _ in cols], axis=1),
        np.asarray([q for _, q, _ in cols]),
        np.asarray([t for _, _, t in cols]),
    )


def _follows_composition(model, channel) -> bool:
    """Whether a channel's weights move with the model's composition parameters."""
    if isinstance(channel, Measure):
        return any(k in COMPOSITION_CHANNELS for k, _ in channel.keywords)
    return channel in COMPOSITION_CHANNELS and channel not in model.species_index


def measure_map(model, channels) -> MeasureMap:
    """The linear map from a stream of ``model`` to its measured ``channels``.

    Parameters
    ----------
    model : CompiledModel
        The stream's model.
    channels : sequence or None
        The channels (see the module docstring) -- species names, measurement
        keywords, :class:`Measure` objects or measure expressions; ``None``
        measures every species.

    Returns
    -------
    MeasureMap

    Raises
    ------
    KeyError
        If a channel names no species or measurement of ``model``, or a
        measurement the model cannot give (``TSS`` of a digester).
    ValueError
        If ``channels`` is empty, or a measure expression cannot be read
        (:class:`MeasureSyntaxError`).
    """
    n = model.n_species
    if channels is None:
        return MeasureMap(np.eye(n), np.zeros(n), np.zeros(n), (), np.zeros(0), np.zeros((0, n, n)))
    # Expressions are read once here, so every consumer below (and the dW probe,
    # which re-weighs the same channels) works on resolved measures.
    channels = tuple(as_measure(c) for c in channels)
    if not channels:
        raise ValueError("an observable must measure at least one channel")
    theta0 = np.asarray(model.default_parameters(), float)
    W, q, t = _weights(model, channels, theta0)
    params, values, slopes = [], [], []
    if any(_follows_composition(model, c) for c in channels):
        # Which parameters move the weights, and by how much. Composition contents
        # are affine in their fractions, so a central difference gives the exact
        # slope; a dependence that is not affine (a molecular weight in a
        # precipitate's P content) is linearized at the defaults.
        for i, name in enumerate(model.parameters):
            step = max(abs(theta0[i]) * 1e-3, 1e-6)
            up, down = theta0.copy(), theta0.copy()
            up[i] += step
            down[i] -= step
            slope = (_weights(model, channels, up)[0] - _weights(model, channels, down)[0]) / (
                2 * step
            )
            slope[np.abs(slope) < 1e-12 * max(1.0, float(np.abs(W).max()))] = 0.0
            if not np.any(slope):
                continue
            params.append(name)
            values.append(theta0[i])
            slopes.append(slope)
    dW = np.stack(slopes) if slopes else np.zeros((0, n, len(channels)))
    return MeasureMap(W, q, t, tuple(params), np.asarray(values, float), dW)
