"""Answers of the worker delivered late and out of order (review of #2173)."""
from tests.ui.test_parameter_set_panel import *  # noqa: F403
G = "aerobic_growth_heterotrophs"
def test_out_of_order(bsm1, monkeypatch):
    ed, worker, _ = bsm1; held = []
    monkeypatch.setattr(ed, "_off_page", lambda work, done: held.append((work, done)))
    def put(v):
        ed._remember(); p = ed.doc.model_parameters("asm1")
        p.pop("Y_H", None) if v is None else p.__setitem__("Y_H", v); ed.publish(); return len(held) - 1
    shown = lambda: (ed.state.model_values or {}).get(G, {}).get("SS")
    def answer(i): w, d = held[i]; r = w(); d(r)
    a, b = put(0.5), put(0.4); assert shown() is None
    answer(b); assert shown() == "-2.5"
    answer(a); assert shown() == "-2.5"
    a = put(0.5); b = put(None); answer(b); assert shown() == "-1.493"
    answer(a); assert shown() == "-1.493"
    a = put(0.5); held[a][1](RuntimeError("worker gone")); assert shown() is None
    n = len(held); ed.publish(); print("\nasked again after an error:", len(held) - n)
    a = put(0.45); ed.undo(); ed.undo(); late = len(held) - 1; answer(a); print("after two undos, the late answer shows:", shown()); answer(late); print("own answer:", shown())
