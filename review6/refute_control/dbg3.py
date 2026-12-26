"""Where do the 13 digester<-t4 entries of a pump that is exactly off at t0 come from: the probe or the structure?"""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve")
from reverse_gradient_pump_started_later import build
from aquakin.integrate.colored_jacobian import jacobian_sparsity_pattern
from aquakin.plant import colored
m = aquakin.load_model("asm1"); o = colored.ColoredJacobianManager._structural_plant_pattern
def spy(self, coupling_mask=None):
    L = self.plant._state_layout; s = lambda n: slice(L[n][0], sum(L[n]))
    b = coupling_mask[s("digester"), s("t4")]; print("  probe mask digester<-t4", int(b.sum()), "rows,cols", np.argwhere(b).tolist()[:13]); return o(self, coupling_mask)
colored.ColoredJacobianManager._structural_plant_pattern = spy
for st in ("2", "12"):
    p = build(m, start=st); y = p.initial_state(); P = p.default_parameters(); L = p._state_layout
    J = np.asarray(jax.jacfwd(lambda z: p._rhs(0., z, P))(y)); b = J[L["digester"][0]:sum(L["digester"]), L["t4"][0]:sum(L["t4"])]
    print(st, "largest |J| digester<-t4 at t0", abs(b).max()); p._colored.adjoint_jacobian_builder(0., 1e-6, 1e-6, y0=y)
    from aquakin.core.time_expr import _step; print("  step(-a) =", float(_step(jnp.asarray(-float(st)))))
