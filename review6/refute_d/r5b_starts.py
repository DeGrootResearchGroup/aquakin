"""Finding 5: share of legal random starts that end below 99 % D-efficiency with success=True (same problem as r5_local),
and how many raise. Compare origin/main with the checkout (PR 1995)."""
src = open("r5_local.py").read(); exec(src[:src.index("for st in")])
rng = np.random.default_rng(3); lo = cr = 0; n = 60
for _ in range(n):
    st = np.sort(rng.uniform(.5, 59, 2)); st[1] = max(st[1], st[0]+.6)
    try: r = aquakin.optimize_experiment(R, aquakin.Experiment(jnp.array([1., 0.]), st, s, observed_species=["B"]), ["r1.k", "r2.k"], time_bounds=(.1, 60.), min_spacing=.5)
    except Exception as e: cr += 1; print("   raises from", st.round(2)); continue
    lo += r.success and r.value < D.max()-.02
print(f"poorer optimum with success=True from {lo}/{n} starts, raised {cr}/{n}")
