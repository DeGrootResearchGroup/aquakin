"""The study dialog's draft (``aquakin_ui.study_form``): settings to editable
values and back, for every kind, against the form aquakin describes."""

import pytest

from aquakin.study import study_form
from aquakin.study.study import _check_kind, _Study
from aquakin_ui.study_form import draft_for, fields_for, missing, study_from

FORM = study_form()

STUDIES = [
    {
        "kind": "simulate",
        "description": "Two weeks",
        "parameters": {"asm1.muH": 5.0},
        "influents": {"feed": "dry.csv"},
        "initial_state": "steady",
        "time": {"t_span": [0.0, 14.0], "t_eval": {"start": 0.0, "stop": 14.0, "num": 57}},
        "streams": ["effluent"],
        "observables": [
            {"stream": "effluent", "channels": ["TN", {"measure": "half_SS", "weights": {"SS": 0.5}}]},
            {"stream": "tank3.out"},
        ],
    },
    {
        "kind": "fisher",
        "free": ["asm1.muH", "asm1.KS"],
        "observables": [{"stream": "effluent", "channels": ["SNH", "COD"]}],
        "t_obs": [0.5, 1.0, 1.5],
        "t_span": [0.0, 2.0],
        "sigma": [0.2, 2.0],
        "relative_sigma": True,
        "sigma_floor": 0.01,
        "sensitivity": "reverse",
        "integrator": {"rtol": 1e-8, "max_steps": 100000000, "order": 5, "colored_jacobian": False},
    },
    {
        "kind": "calibrate",
        "initial_state": "../seed.yaml",
        "free": ["asm1.muH"],
        "observables": [{"stream": "effluent", "channels": ["SNH"]}],
        "data": "obs.csv",
        "sigma": 0.5,
        "transforms": {"asm1.muH": "positive_log"},
        "use_priors": True,
        "n_starts": 3,
        "laplace": True,
    },
    {
        "kind": "profile",
        "free": ["asm1.muH", "asm1.KS"],
        "observables": [{"stream": "effluent", "channels": ["SNH"]}],
        "data": "obs.csv",
        "estimate_sigma": True,
        "profile": "asm1.muH",
        "grid": {"start": 3.0, "stop": 6.0, "num": 7},
        "delta": 3.0,
    },
    {
        "kind": "rank",
        "free": ["asm1.muH"],
        "candidates": [
            {"name": "ammonia", "observables": [{"stream": "effluent", "channels": ["SNH"]}], "sigma": 0.2},
            {"name": "both", "observables": [{"stream": "effluent", "channels": ["SNH", "SNO"]}], "sigma": [0.2, 0.5]},
        ],
        "base": {"name": "online", "observables": [{"stream": "effluent", "channels": ["Q"]}], "sigma": 10.0},
        "t_obs": {"start": 0.1, "stop": 1.0, "num": 10},
        "criterion": "A",
    },
    {
        "kind": "scenarios",
        "description": "Aeration options",
        "parameters": {"asm1.muH": 5.0},
        "scenarios": {"base": {}, "low_DO": {"tank3.kla": 120.0, "tank4.kla": 120.0}},
        "streams": ["effluent"],
    },
    {
        "kind": "scenarios",
        "sweep": {"tank3.kla": [60.0, 120.0], "tank4.V": {"start": 1000.0, "stop": 2000.0, "num": 3}},
        "time": {"t_span": [0.0, 7.0]},
        "states": "none",
        "observables": [{"stream": "effluent", "channels": ["TN"]}],
    },
    {
        "kind": "evaluate",
        "description": "Permit check",
        "simulation": "two-weeks",
        "window": [7.0, 14.0],
        "channels": ["TN", "SNH", "BOD5 = 0.65*[SS] + 0.65*[XS]"],
        "limits": [
            {"stream": "effluent", "channel": "TN", "max": 10.0, "period": 7.0},
            {"stream": "effluent", "channel": "TSS", "max": 25.0, "basis": "percentile", "q": 95.0},
            {"stream": "effluent", "channel": "SNH", "max": 4.0, "basis": "time_above", "allowed": 0.05},
        ],
        "indices": True,
        "costs": {"currency": "CAD", "energy_price": 0.1, "sludge_disposal_price": 80.0},
        "grid_factor": 0.4,
        "aeration_system": {"depth": 4.5, "blower_efficiency": 0.7},
        "do_saturation": 9.0,
        "digester_feed_T_C": 12.0,
        "digester_T_C": 37.0,
    },
]  # fmt: skip


@pytest.mark.parametrize("study", STUDIES, ids=[s["kind"] for s in STUDIES])
def test_a_study_round_trips_through_its_draft(study):
    draft = draft_for(FORM, study["kind"], study)
    assert study_from(FORM, study["kind"], draft) == study
    checked = _Study.model_validate(study)
    _check_kind(checked, "here")


def test_a_new_draft_gives_the_defaults_and_a_kind_change_keeps_what_applies():
    draft = draft_for(FORM, "fisher")
    assert study_from(FORM, "fisher", draft) == {"kind": "fisher"}
    assert draft["sensitivity"] == "forward" and draft["t_obs"]["mode"] == "grid"
    fisher = STUDIES[1]
    as_rank = study_from(FORM, "rank", draft_for(FORM, "rank", fisher))
    assert as_rank["free"] == fisher["free"] and "observables" not in as_rank
    assert [f["name"] for f in fields_for(FORM, "rank") if f["required"]] == [
        "free",
        "candidates",
        "t_obs",
    ]


def test_edited_drafts_read_back_and_bad_text_is_named():
    draft = draft_for(FORM, "fisher")
    draft["free"] = ["asm1.muH", ""]
    draft["observables"] = [
        {"stream": "effluent", "channels": ["SNH"]},
        {"stream": "", "channels": []},
    ]
    draft["t_obs"] = {"mode": "list", "start": "", "stop": "", "num": "", "list": "0.5; 1, 2"}
    draft["sigma"] = " 0.3 "
    draft["parameters"] = [{"name": "asm1.KS", "value": "12"}, {"name": "", "value": ""}]
    study = study_from(FORM, "fisher", draft)
    assert study == {
        "kind": "fisher",
        "parameters": {"asm1.KS": 12.0},
        "free": ["asm1.muH"],
        "observables": [{"stream": "effluent", "channels": ["SNH"]}],
        "t_obs": [0.5, 1.0, 2.0],
        "sigma": 0.3,
    }
    for change, message in (
        ({"sigma": "small"}, "Measurement error: 'small' is not a number"),
        ({"sigma": "nan"}, "is not a finite number"),
        (
            {"t_obs": {**draft["t_obs"], "mode": "grid", "start": "1", "stop": "", "num": ""}},
            "give the start",
        ),
        (
            {"t_obs": {**draft["t_obs"], "mode": "grid", "start": "0", "stop": "1", "num": "2.5"}},
            "not a whole number",
        ),
        ({"parameters": [{"name": "asm1.KS", "value": "x"}]}, "Parameters asm1.KS"),
    ):
        with pytest.raises(ValueError, match=message):
            study_from(FORM, "fisher", {**draft, **change})


def test_initial_states_runs_and_sensor_sets_that_are_incomplete():
    draft = draft_for(FORM, "simulate")
    draft["initial_state"] = {"mode": "file", "file": ""}
    with pytest.raises(ValueError, match="give the file of the state"):
        study_from(FORM, "simulate", draft)
    draft = draft_for(FORM, "simulate")
    draft["time"] = {**draft["time"], "dynamic": True, "start": "0", "stop": "2", "unit": "h"}
    assert study_from(FORM, "simulate", draft)["time"] == {"t_span": [0.0, 2.0], "time_unit": "h"}

    draft = draft_for(FORM, "rank")
    draft["candidates"] = [
        {"name": "", "sigma": "", "observables": []},  # an empty row is ignored
        {"name": "", "sigma": "1", "observables": [{"stream": "effluent", "channels": ["SNH"]}]},
    ]
    with pytest.raises(ValueError, match="give each sensor set a name"):
        study_from(FORM, "rank", draft)
    draft["candidates"][1]["name"], draft["candidates"][1]["sigma"] = "a", ""
    with pytest.raises(ValueError, match="Candidates a: give its measurement error"):
        study_from(FORM, "rank", draft)


def test_what_a_study_still_needs_is_named_by_label():
    assert missing(FORM, "fisher", {"kind": "fisher"}) == (
        "Still needed: Free parameters, Measured channels, Sampling times, Measurement error."
    )
    for study in STUDIES:
        assert missing(FORM, study["kind"], study) is None


def test_an_unknown_field_type_is_refused_and_an_empty_number_left_out():
    form = {
        "kinds": [{"kind": "k", "fields": ["x", "n"], "required": []}],
        "fields": {
            "x": {"type": "colour", "label": "X", "default": None, "help": "."},
            "n": {"type": "number", "label": "N", "default": None, "help": "."},
        },
    }
    with pytest.raises(ValueError, match="unknown field type 'colour'"):
        draft_for(form, "k")
    with pytest.raises(ValueError, match="unknown field type 'colour'"):
        study_from(form, "k", {"x": "red", "n": " "})
    assert study_from(
        {**form, "kinds": [{"kind": "k", "fields": ["n"], "required": []}]}, "k", {"n": " "}
    ) == {"kind": "k"}


def test_a_measure_expression_rides_through_the_draft_as_typed():
    """A channel of the user's own is typed into the channels combobox, so it
    travels as a plain string -- the draft must not mistake it for a name it
    does not know and drop it."""
    study = {
        "kind": "simulate",
        "observables": [
            {"stream": "effluent", "channels": ["SNH", "BOD5 = 0.65*[SS] + 0.65*[XS]"]}
        ],
    }
    draft = draft_for(FORM, "simulate", study)
    assert draft["observables"][0]["channels"] == ["SNH", "BOD5 = 0.65*[SS] + 0.65*[XS]"]
    assert study_from(FORM, "simulate", draft) == study


def test_a_structured_measure_keeps_its_keywords_through_the_draft():
    """The dialog shows a stored measure as its name and carries the rest in
    ``measures``; a measure built on a keyword must survive that round trip."""
    study = {
        "kind": "simulate",
        "observables": [
            {
                "stream": "effluent",
                "channels": [{"measure": "half_TN", "keywords": {"TN": 0.5}, "weights": {}}],
            }
        ],
    }
    draft = draft_for(FORM, "simulate", study)
    assert draft["observables"][0]["channels"] == ["half_TN"]
    assert study_from(FORM, "simulate", draft) == study


def test_the_channels_help_says_a_channel_can_be_written_out():
    """The dialog renders each field's help above it, so this is where a user
    learns the expression form exists."""
    [field] = [f for f in fields_for(FORM, "simulate") if f["name"] == "observables"]
    assert "0.65*[SS]" in field["help"]


@pytest.mark.parametrize("states", ["none", ["tank1", "settler"]])
def test_the_units_whose_states_are_saved_round_trip_through_the_draft(states):
    study = {
        "kind": "simulate",
        "time": {"t_span": [0.0, 1.0]},
        "streams": ["effluent"],
        "states": states,
        "boundaries": False,
    }
    draft = draft_for(FORM, "simulate", study)
    expected = {"mode": states, "units": []} if states == "none" else {"mode": "chosen", "units": states}
    assert draft["states"] == expected
    assert draft["boundaries"] is False
    assert study_from(FORM, "simulate", draft) == study
    _check_kind(_Study.model_validate(study), "here")


def test_every_units_state_is_the_default_and_an_empty_choice_is_refused():
    draft = draft_for(FORM, "simulate")
    assert draft["states"] == {"mode": "all", "units": []} and draft["boundaries"] is True
    assert "states" not in study_from(FORM, "simulate", {**draft, "streams": ["effluent"]})
    chosen = {**draft, "states": {"mode": "chosen", "units": [" "]}}
    with pytest.raises(ValueError, match="Unit states saved: choose the units, or save all of them or none"):
        study_from(FORM, "simulate", chosen)


def test_an_edited_aeration_system_reads_back_as_numbers_and_a_word_is_refused():
    """A design's rows read back as a mapping of numbers, an empty row skipped;
    a value that is not a number is refused by its setting's name."""
    draft = draft_for(FORM, "evaluate", {"simulation": "run"})
    draft["aeration_system"] = [
        {"name": "depth", "value": " 4 "},
        {"name": "sote", "value": "0.3"},
        {"name": "", "value": ""},
    ]
    assert study_from(FORM, "evaluate", draft)["aeration_system"] == {"depth": 4.0, "sote": 0.3}
    draft["aeration_system"] = [{"name": "depth", "value": "deep"}]
    with pytest.raises(ValueError, match="Aeration system depth: 'deep' is not a number"):
        study_from(FORM, "evaluate", draft)


def test_edited_limits_and_prices_read_back_and_an_incomplete_limit_is_named():
    draft = draft_for(FORM, "evaluate", {"simulation": "run"})
    blank = {"stream": "", "channel": "", "max": "", "basis": "mean", "period": "", "q": "", "allowed": ""}
    draft["limits"] = [
        {**blank, "stream": "effluent", "channel": "TN", "max": " 10 ", "period": "30"},
        blank,  # an added row left empty is skipped
    ]
    draft["costs"] = [
        {"name": "currency", "value": "EUR"},
        {"name": "energy_price", "value": "0.2"},
        {"name": "", "value": ""},
    ]
    assert study_from(FORM, "evaluate", draft) == {
        "kind": "evaluate",
        "simulation": "run",
        "limits": [{"stream": "effluent", "channel": "TN", "max": 10.0, "period": 30.0}],
        "costs": {"currency": "EUR", "energy_price": 0.2},
    }
    for limit, message in (
        ({**blank, "stream": "effluent", "channel": "TN"}, "Limits: give each limit its stream"),
        ({**blank, "channel": "TN", "max": "1"}, "Limits: give each limit its stream"),
        (
            {**blank, "stream": "effluent", "channel": "TN", "max": "1", "q": "high"},
            "Limits effluent TN q: 'high' is not a number",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            study_from(FORM, "evaluate", {**draft, "limits": [limit]})


def test_edited_scenarios_and_sweeps_read_back_and_an_unnamed_one_is_refused():
    draft = draft_for(FORM, "scenarios", {"streams": ["effluent"]})
    draft["scenarios"] = [
        {"name": " base ", "values": []},  # no values: the study's own parameters
        {"name": "aerated", "values": [{"name": "tank3.kla", "value": " 240 "}, {"name": "", "value": ""}]},
        {"name": "", "values": []},  # an added scenario left empty is skipped
    ]
    assert study_from(FORM, "scenarios", draft) == {
        "kind": "scenarios",
        "streams": ["effluent"],
        "scenarios": {"base": {}, "aerated": {"tank3.kla": 240.0}},
    }
    empty = {"mode": "list", "start": "", "stop": "", "num": "", "list": ""}
    swept = {
        **draft,
        "scenarios": [],
        "sweep": [
            {**empty, "name": "tank3.kla", "list": "60, 120"},
            {**empty, "name": "tank4.V", "mode": "grid", "start": "1000", "stop": "2000", "num": "3"},
            {**empty, "name": ""},
        ],
    }
    assert study_from(FORM, "scenarios", swept)["sweep"] == {
        "tank3.kla": [60.0, 120.0],
        "tank4.V": {"start": 1000.0, "stop": 2000.0, "num": 3},
    }
    for field, rows, message in (
        ("scenarios", [{"name": "", "values": [{"name": "tank3.kla", "value": "1"}]}],
         "Scenarios: give each scenario a name"),
        ("scenarios", [{"name": "a", "values": [{"name": "tank3.kla", "value": "high"}]}],
         "Scenarios a tank3.kla: 'high' is not a number"),
        ("sweep", [{**empty, "list": "1, 2"}], "Sweep: give each swept parameter's name"),
        ("sweep", [{**empty, "name": "tank3.kla"}], "Sweep tank3.kla: give its values"),
    ):
        with pytest.raises(ValueError, match=message):
            study_from(FORM, "scenarios", {**draft, field: rows})


def _named(*pairs):
    return [{"name": n, "value": v} for n, v in pairs]


def _scenario(name, *pairs):
    return {"name": name, "values": _named(*pairs), "influents": []}


_GRID = {"mode": "list", "start": "", "stop": "", "num": "", "list": "1, 2"}
_CHANNELS = {"channels": ["SNH"], "measures": {}}
_SET = {"name": "a", "sigma": "0.1", "observables": [{"stream": "effluent", **_CHANNELS}]}


@pytest.mark.parametrize(
    ("kind", "field", "rows", "message"),
    [
        ("simulate", "parameters", _named(("asm1.muH", "3"), ("asm1.muH", "8")),
         "Parameters: asm1.muH is given two values"),
        ("simulate", "parameters", _named(("", "9")),
         "Parameters: choose what the value 9 is for"),
        ("simulate", "parameters", _named(("asm1.muH", " ")),
         "Parameters asm1.muH: give its value"),
        ("simulate", "observables", [{"stream": "", **_CHANNELS}],
         "choose the stream of each row of channels"),
        ("scenarios", "scenarios", [_scenario("low", ("asm1.muH", "3")), _scenario("low", ("asm1.muH", "8"))],
         "Scenarios: low is given to two scenarios"),
        ("scenarios", "scenarios", [_scenario("typo", ("", "9"))],
         "Scenarios typo: choose what the value 9 is for"),
        ("scenarios", "sweep", [{**_GRID, "name": "tank3.kla"}, {**_GRID, "name": "tank3.kla", "list": "3"}],
         "Sweep: tank3.kla is given two sets of values"),
        ("evaluate", "costs", _named(("energy_price", "")), "energy_price: give its value"),
        ("evaluate", "costs", _named(("", "0.2")), "choose what the value 0.2 is for"),
        ("evaluate", "costs", _named(("energy_price", "0.2"), ("energy_price", "0.3")),
         "energy_price is given two values"),
        ("calibrate", "transforms", [{"name": "asm1.muH", "transform": "none"}, {"name": "asm1.muH", "transform": "positive_log"}],
         "asm1.muH is given two transforms"),
        ("calibrate", "transforms", [{"name": "", "transform": "none"}],
         "choose the parameter of the none transform"),
        ("rank", "candidates", [_SET, _SET], "a is given to two sensor sets"),
        ("rank", "candidates", [{"name": "", "sigma": "0.1", "observables": []}],
         "give each sensor set a name"),
    ],
)
def test_a_row_that_would_be_lost_is_refused_by_name(kind, field, rows, message):
    """The settings are kept by name, so a repeated name would keep only its last
    row, and a row without one would be dropped."""
    draft = draft_for(FORM, kind)
    assert field in draft
    with pytest.raises(ValueError, match=message):
        study_from(FORM, kind, {**draft, field: rows})


def test_an_added_transform_left_as_it_was_is_left_out():
    draft = draft_for(FORM, "calibrate")
    draft["transforms"] = [
        {"name": "asm1.muH", "transform": "none"},
        {"name": "", "transform": "positive_log"},
    ]
    assert study_from(FORM, "calibrate", draft)["transforms"] == {"asm1.muH": "none"}


def test_edited_influent_tables_read_back_and_an_incomplete_row_is_named():
    draft = draft_for(FORM, "simulate")
    assert draft["influents"] == []
    draft["influents"] = [
        {"name": "feed", "file": " dry.csv "},
        {"name": "", "file": ""},
        {"name": "septage", "file": "trucks.csv"},
    ]
    study = study_from(FORM, "simulate", draft)
    assert study == {"kind": "simulate", "influents": {"feed": "dry.csv", "septage": "trucks.csv"}}
    for row, message in [
        ({"name": "", "file": "wet.csv"}, "Influent tables: choose the influent that wet.csv feeds"),
        ({"name": "feed", "file": ""}, "Influent tables: give the table that feeds feed"),
        ({"name": "feed", "file": "wet.csv"}, "Influent tables: feed is given two tables"),
    ]:
        draft["influents"] = [{"name": "feed", "file": "dry.csv"}, row]
        with pytest.raises(ValueError, match=message):
            study_from(FORM, "simulate", draft)


def test_a_scenarios_own_influent_tables_round_trip_and_an_incomplete_row_is_named():
    """A scenario's tables are rows of their own in its card, read back beside
    its parameter values; a scenario with only a table is kept."""
    study = {
        "kind": "scenarios",
        "influents": {"feed": "dry.csv"},
        "scenarios": {"base": {}, "storm": {"tank3.kla": 240.0, "influents": {"feed": "storm.csv"}}},
        "streams": ["effluent"],
    }
    draft = draft_for(FORM, "scenarios", study)
    assert draft["scenarios"][1] == {
        "name": "storm",
        "values": [{"name": "tank3.kla", "value": "240.0"}],
        "influents": [{"name": "feed", "file": "storm.csv"}],
    }
    assert study_from(FORM, "scenarios", draft) == study
    draft["scenarios"] = [{"name": "wet", "values": [], "influents": [{"name": "feed", "file": " wet.csv "}]}]
    assert study_from(FORM, "scenarios", draft)["scenarios"] == {"wet": {"influents": {"feed": "wet.csv"}}}
    draft["scenarios"] = [{"name": "wet", "values": [], "influents": [{"name": "feed", "file": ""}]}]
    with pytest.raises(ValueError, match="Scenarios wet influents: give the table that feeds feed"):
        study_from(FORM, "scenarios", draft)


def test_colored_jacobian_is_offered_and_its_word_round_trips():
    assert "colored_jacobian" in FORM["fields"]["integrator"]["choices"]
    study = {"kind": "fisher", "integrator": {"order": 3, "colored_jacobian": True}}
    draft = draft_for(FORM, "fisher", study)
    assert {"name": "colored_jacobian", "value": "true"} in draft["integrator"]
    assert study_from(FORM, "fisher", draft)["integrator"]["colored_jacobian"] is True


def test_reuse_jacobian_is_offered_and_its_word_round_trips():
    assert "reuse_jacobian" in FORM["fields"]["integrator"]["choices"]
    study = {"kind": "simulate", "integrator": {"reuse_jacobian": True}}
    draft = draft_for(FORM, "simulate", study)
    assert {"name": "reuse_jacobian", "value": "true"} in draft["integrator"]
    assert study_from(FORM, "simulate", draft)["integrator"] == {"reuse_jacobian": True}


def test_a_sensor_sets_noise_model_survives_an_edit_of_the_study():
    """A rank study's sensor sets keep the settings the dialog does not edit
    (``relative_sigma``, ``sigma_floor``) through an edit of something else (#1485)."""
    noise = {"relative_sigma": True, "sigma_floor": 0.05}
    study = {
        "kind": "rank",
        "free": ["asm1.muH"],
        "candidates": [
            {"name": n, "observables": [{"stream": "effluent", "channels": [c]}], "sigma": 0.1, **noise}
            for n, c in (("a", "SNH"), ("b", "SO"))
        ],
        "base": {"name": "base", "observables": [{"stream": "effluent", "channels": ["TN"]}], "sigma": 0.1, **noise},
        "t_obs": [0.1, 0.2],
    }  # fmt: skip
    draft = draft_for(FORM, "rank", study)
    draft["description"] = "only the description was edited"
    assert study_from(FORM, "rank", draft) == {**study, "description": draft["description"]}
    _check_kind(_Study.model_validate(study), "here")


@pytest.mark.parametrize("text", ["1,5", " 0,5 ", "0.2; 1,5"])
def test_a_decimal_comma_in_a_list_of_numbers_is_refused_with_both_readings(text):
    """``1,5`` is one number with a decimal comma or two numbers: the dialog
    names both ways to write it rather than read two numbers (#1485), and each
    way it names reads back as it says."""
    draft = draft_for(FORM, "fisher")
    for field in ("sigma", "t_obs"):
        value = text if field == "sigma" else {**draft["t_obs"], "mode": "list", "list": text}
        with pytest.raises(ValueError, match="could be one number with a decimal comma or two"):
            study_from(FORM, "fisher", {**draft, field: value})
    with pytest.raises(ValueError) as refused:
        study_from(FORM, "fisher", {**draft, "sigma": "1,5"})
    one, two = str(refused.value).split("write ")[1].split(" for one, or ")
    assert study_from(FORM, "fisher", {**draft, "sigma": one.strip("'")})["sigma"] == 1.5
    two = two.removesuffix(" for two").strip("'")
    assert study_from(FORM, "fisher", {**draft, "sigma": two})["sigma"] == [1.0, 5.0]
    # A list with a space after each comma, or of decimals with points, is read as before.
    assert study_from(FORM, "fisher", {**draft, "sigma": "0.1,0.5"})["sigma"] == [0.1, 0.5]
    assert study_from(FORM, "fisher", {**draft, "sigma": "1,2,3"})["sigma"] == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("text", "given", "one", "several"),
    [
        ("2,5, 3,8", "2,5", 2.5, [2.0, 5.0]),
        ("1, 2,5e1", "2,5e1", 25.0, [2.0, 50.0]),
        ("0.5 ,3,8", "3,8", 3.8, [3.0, 8.0]),
        ("1,234.5", "1,234.5", 1234.5, [1.0, 234.5]),
        ("7; 1,000,000", "1,000,000", 1e6, [1.0, 0.0, 0.0]),
    ],
)
def test_an_ambiguous_number_within_a_list_is_refused(text, given, one, several):
    """A list of decimal commas, or of thousands with commas, was read as twice
    as many numbers, and a sweep ran them (#2007). The two ways to write it that
    the message names read back as they say."""

    def swept(listed):
        rows = [{"name": "asm1.muH", "mode": "list", "list": listed}]
        draft = {**draft_for(FORM, "scenarios"), "sweep": rows}
        return study_from(FORM, "scenarios", draft)["sweep"]["asm1.muH"]

    with pytest.raises(ValueError, match=f"'{given}' could be one number") as refused:
        swept(text)
    first, second = str(refused.value).split("write ")[1].split(" for one, or ")
    assert swept(first.strip("'")) == [one]
    assert swept(second.rsplit(" for ", 1)[0].strip("'")) == several


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("100,200,300", [100.0, 200.0, 300.0]),
        ("0.5,1.5, 2", [0.5, 1.5, 2.0]),
        ("1, 2, 3,", [1.0, 2.0, 3.0]),
        ("1.5; 2.5", [1.5, 2.5]),
    ],
)
def test_a_list_that_reads_one_way_is_read(text, numbers):
    draft = {**draft_for(FORM, "fisher"), "sigma": text}
    assert study_from(FORM, "fisher", draft)["sigma"] == numbers
