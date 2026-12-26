from coloured_gradient_pump_off_at_start import *
m = model(); p = build(m, "900*step(t-0.5)"); y = p.initial_state(); P0 = p.default_parameters()
b = p._colored.adjoint_jacobian_builder(0., 1e-8, 1e-8, y0=y); r = p._colored._adjoint_builder
print("ok", r[2], "colors", r[1]); pat = np.asarray(r[4].pattern); print(pat.astype(int))
print(p._state_layout)
