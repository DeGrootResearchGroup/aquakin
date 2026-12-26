"""Which unit pairs the backward pattern holds when the pump is off at t0, and at what t0 it is built."""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve")
from reverse_gradient_pump_started_later import build
import f2_natural as F
from aquakin.plant import colored
o = colored.ColoredJacobianManager.adjoint_jacobian_builder
def spy(self, t0, *a, **k): print("   built at t0", t0, flush=True); return o(self, t0, *a, **k)
colored.ColoredJacobianManager.adjoint_jacobian_builder = spy
def blk(p, a, b):
    ab = p._colored._adjoint_builder; L = p._state_layout
    if ab is None: return "no builder"
    if not ab[2]: return "guard failed -> dense"
    P = np.asarray(ab[4].pattern); return int(P[L[a][0]:sum(L[a]), L[b][0]:sum(L[b])].sum())
m = F.m
for start, T in (("2", 5.), ("12", 15.)):
    p = build(m, start=start); p.initial_state(); i = p._state_layout["digester"][0]+m.species_index["XB_H"]
    g = lambda **k: float(p.dynamic_sensitivity(output_fn=lambda s: s.state[-1][i:i+1], t_span=(0., T), wrt=["asm1.bH"], **k)[0, 0])
    print("reviewer plant", start, T, "coloured", g(), "forward", g(mode="forward"), "digester<-t4 entries", blk(p, "digester", "t4"), flush=True)
for n, a, b in (("ir_takacs", "t1", "t3"), ("level", "t1", "eq")):
    p, _ = F.__dict__[n](); p.initial_state(); y = p.initial_state(); p._colored.adjoint_jacobian_builder(0., 1e-6, 1e-6, y0=y); print(n, f"{a}<-{b}", blk(p, a, b), flush=True)
