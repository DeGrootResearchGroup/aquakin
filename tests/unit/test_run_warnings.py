"""Collecting a run's warnings (`aquakin/utils/run_warnings.py`) without changing
what the caller sees of them."""

import warnings

import pytest

from aquakin.utils.run_warnings import KEPT_PER_CLASS, collect_warnings, raised_in, warning_text


class OddWarning(UserWarning):
    pass


def _warn(message="odd", category=OddWarning):
    warnings.warn(message, category, stacklevel=1)


def _seen(action=None, raise_them=_warn, **filter_by):
    """What a caller with that filter is shown, without and with collecting."""
    shown = []
    for collecting in (False, True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.resetwarnings()
            if action:
                warnings.filterwarnings(action, **filter_by)
            if collecting:
                with collect_warnings() as collected:
                    raise_them()
            else:
                raise_them()
        shown.append([(w.category, str(w.message), w.filename, w.lineno) for w in caught])
    return shown[0], shown[1], collected


def _several():
    for message in ("a", "a", "b"):
        _warn(message)
    _warn("a")


@pytest.mark.parametrize(
    ("action", "filter_by", "n_shown"),
    [
        (None, {}, 2),
        ("default", {}, 2),
        ("always", {}, 4),
        ("once", {}, 2),
        ("module", {}, 2),
        ("ignore", {}, 0),
        ("ignore", {"message": "b"}, 1),
        ("ignore", {"category": OddWarning}, 0),
        ("ignore", {"category": RuntimeWarning}, 2),
        ("ignore", {"module": __name__.replace(".", r"\.") + "$"}, 0),
        ("ignore", {"module": "another"}, 2),
        ("ignore", {"lineno": 10**6}, 2),
    ],
)
def test_the_caller_is_shown_what_its_filters_say_and_every_distinct_one_is_collected(
    action, filter_by, n_shown
):
    without, with_collecting, collected = _seen(action, _several, **filter_by)
    assert with_collecting == without
    assert len(without) == n_shown
    assert collected == [
        {"class": "OddWarning", "message": "a"},
        {"class": "OddWarning", "message": "b"},
    ]


def test_one_the_caller_was_shown_before_is_still_collected():
    """Python shows a warning once per place; a second run raises it again."""
    with warnings.catch_warnings():
        warnings.resetwarnings()
        for _ in range(2):
            with pytest.warns(OddWarning), collect_warnings() as collected:
                _warn()
            assert collected == [{"class": "OddWarning", "message": "odd"}]


def test_a_filter_that_raises_still_raises_where_the_warning_is():
    with warnings.catch_warnings():
        warnings.simplefilter("error", OddWarning)
        with pytest.raises(OddWarning, match="odd"), collect_warnings() as collected:
            _warn()
            pytest.fail("the warning did not stop the block")
    assert collected == [{"class": "OddWarning", "message": "odd"}]


def test_one_that_the_block_silences_itself_is_not_collected():
    with collect_warnings() as collected:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OddWarning)  # the block silencing its own
            _warn()
        with warnings.catch_warnings(record=True):
            _warn()
    assert collected == []


@pytest.mark.parametrize("category", [DeprecationWarning, PendingDeprecationWarning, ImportWarning])
def test_a_class_python_hides_from_scripts_is_shown_as_before_but_not_collected(category):
    without, with_collecting, collected = _seen("always", lambda: _warn(category=category))
    assert with_collecting == without and len(without) == 1
    assert collected == []


def test_the_callers_own_way_of_showing_warnings_is_used_and_put_back(monkeypatch):
    shown = []

    def mine(message, *args):
        shown.append(str(message))

    monkeypatch.setattr(warnings, "showwarning", mine)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        before = list(warnings.filters)
        with collect_warnings():
            _warn()
        assert warnings.showwarning is mine and warnings.filters == before
    assert shown == ["odd"]


def test_a_warning_from_another_thread_is_collected():
    import threading

    with pytest.warns(OddWarning), collect_warnings() as collected:
        worker = threading.Thread(target=_warn)
        worker.start()
        worker.join()
    assert collected == [{"class": "OddWarning", "message": "odd"}]


def test_past_a_number_of_messages_a_class_is_counted_and_others_are_still_kept():
    """A sweep's warning quoting its numbers differs in every run."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # only what is collected matters here
        with collect_warnings() as collected:
            for i in [*range(KEPT_PER_CLASS + 3), 0, KEPT_PER_CLASS]:  # the last two are repeats
                _warn(f"pH {i}")
            _warn("other", RuntimeWarning)
    kept = [{"class": "OddWarning", "message": f"pH {i}"} for i in range(KEPT_PER_CLASS)]
    assert collected == [
        *kept,
        {"class": "OddWarning", "left_out": 3},
        {"class": "RuntimeWarning", "message": "other"},
    ]
    assert warning_text(collected[0]) == "OddWarning: pH 0"
    assert warning_text(collected[-2]) == "OddWarning: 3 more with other messages, not kept"


@pytest.mark.parametrize(("module", "n_shown"), [("elsewhere$", 0), ("another", 1)])
def test_a_warning_placed_in_a_file_not_running_is_filtered_by_that_files_name(module, n_shown):
    def raise_it():
        warnings.warn_explicit("odd", OddWarning, "elsewhere.py", 3)

    without, with_collecting, collected = _seen("ignore", raise_it, module=module)
    assert with_collecting == without and len(without) == n_shown
    assert collected == [{"class": "OddWarning", "message": "odd"}]


def test_a_named_part_of_the_run_is_on_what_it_raised_the_left_out_included():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # only what is collected matters here
        with collect_warnings() as collected:
            _warn("before")
            for name in ("dry", "wet", "dry"):
                with raised_in("scenarios", name):
                    _warn("same")
            for i in range(KEPT_PER_CLASS):
                with raised_in("scenarios", f"s{i}"):
                    _warn(f"pH {i}")
    assert collected[0] == {"class": "OddWarning", "message": "before"}
    assert collected[1] == {"class": "OddWarning", "message": "same", "scenarios": ["dry", "wet"]}
    assert collected[-1] == {
        "class": "OddWarning", "left_out": 2,
        "scenarios": [f"s{KEPT_PER_CLASS - 2}", f"s{KEPT_PER_CLASS - 1}"],
    }  # fmt: skip
    assert warning_text(collected[1]) == "OddWarning: same (scenarios: dry, wet)"
