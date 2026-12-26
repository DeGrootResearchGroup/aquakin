"""Finding 6, D criterion only: does PR 1995 (D no longer divided) change how often the search crashes? argv: copies via AQ_ROOT."""
src = open("r6_order.py").read().replace("range(24)", "range(40)").replace('("D", "A", "E", "modified_E")[j % 4]', '"D"').replace("rng.uniform(.5, hi/2, k)", "rng.uniform(.5, hi/2, k)*.8")
exec(src)
