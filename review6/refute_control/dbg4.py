from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve")
from reverse_gradient_pump_started_later import build
from aquakin.plant import colored
m = aquakin.load_model("asm1"); o = colored.ColoredJacobianManager._structural_plant_pattern
def spy(self, coupling_mask=None):
    r = o(self, coupling_mask); L = self.plant._state_layout; s = lambda n: slice(L[n][0], sum(L[n]))
    print("  structural block", int(r[s("digester"), s("t4")].sum()), "probe", int(coupling_mask[s("digester"), s("t4")].sum())); return r
colored.ColoredJacobianManager._structural_plant_pattern = spy
for st in ("2", "12", "12.0", "2", "8"):
    p = build(m, start=st); y = p.initial_state(); L = p._state_layout
    p._colored.adjoint_jacobian_builder(0., 1e-6, 1e-6, y0=y); ab = p._colored._adjoint_builder; s = lambda n: slice(L[n][0], sum(L[n]))
    pat = np.asarray(ab[4].pattern); print(st, "final", int(pat[s("digester"), s("t4")].sum()), pat.shape, "colours", ab[1], "ok", ab[2], {k: v for k, v in L.items() if v[1]}, flush=True)
