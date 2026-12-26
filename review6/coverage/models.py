"""Models and truths of the coverage study, with their closed forms where they exist."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import warnings
import aquakin

def head(name, species):
    s = f"model:\n  name: {name}\n  version: '1.0'\n  description: d\n  references: []\nspecies:\n"
    for n, c in species:
        s += f"  - {{name: {n}, description: {n}, units: g/m3, default_concentration: {c}}}\n"
    return s + "conditions:\n  - {name: T, description: T, units: K, default: 293.15}\nreactions:\n"

DECAY = head("decay", [("A", 10.0), ("B", 0.0)]) + """
  - name: r1
    description: d
    rate: "k * [A]"
    parameters: {k: {value: 0.3, units: "1/d"}}
    stoichiometry: {A: -1, B: 1}
"""
CHAIN = head("chain", [("A", 10.0), ("B", 0.0), ("C", 0.0)]) + """
  - name: r1
    description: d
    rate: "k1 * [A]"
    parameters: {k1: {value: 0.6, units: "1/d"}}
    stoichiometry: {A: -1, B: 1}
  - name: r2
    description: d
    rate: "k2 * [B]"
    parameters: {k2: {value: 0.25, units: "1/d"}}
    stoichiometry: {B: -1, C: 1}
"""
MONOD = head("monod", [("S", 20.0), ("X", 1.0)]) + """
  - name: growth
    description: d
    rate: "mu * [S] / (Ks + [S]) * [X]"
    parameters:
      mu: {value: 2.0, units: "1/d"}
      Ks: {value: 5.0, units: "g/m3"}
    stoichiometry: {S: -2.0, X: 1}
"""

def load(text):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(text)
    return aquakin.load_model_from_file(f.name) if hasattr(aquakin, "load_model_from_file") else aquakin.load_model(f.name)
