"""How far ahead of its switch the schedule 300*step(t-a) is already non-zero, and which start makes the backward pattern drop digester<-t4."""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve")
from reverse_gradient_pump_started_later import build
m = aquakin.load_model("asm1")
for law in (8, 9, 10, 11):
    p = build(m, start=str(law)); p.initial_state(); y = p.initial_state()
    q = float(p.outputs_at(0., y)[("sl", "was")].Q); p._colored.adjoint_jacobian_builder(0., 1e-6, 1e-6, y0=y); ab = p._colored._adjoint_builder; L = p._state_layout
    print("start", law, "pump flow at t=0:", q, "pattern entries", int(np.asarray(ab[4].pattern)[L["digester"][0]:sum(L["digester"]), L["t4"][0]:sum(L["t4"])].sum()) if ab[2] else "guard failed -> dense", flush=True)
