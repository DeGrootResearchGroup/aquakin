"""adm1's printed uptake_acetate and transfer_co2: 10^{pH - 0 - ln(..)/2.30} where 10^{pH - (0 - ln(..)/2.30)} is meant."""
import warnings; warnings.simplefilter("ignore")
import aquakin, re
s = aquakin.load_model("adm1").to_latex()
for k in ("uptake_acetate", "transfer_co2"):
    v = s[k]; print(k, "\n  ", [v[m.start():m.start()+170] for m in re.finditer(r"10\^\{\\mathrm\{pH\} -", v)])
