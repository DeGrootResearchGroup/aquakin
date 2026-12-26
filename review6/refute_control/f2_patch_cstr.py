"""Does dropping the probe mask repair the reviewer's plant (a CSTR target)? forward is RIGHT."""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve")
from reverse_gradient_pump_started_later import build
import f2_natural as F
from aquakin.plant import colored
colored.ColoredJacobianManager._structural_plant_pattern = F.reach
p = build(F.m); p.initial_state(); i = p._state_layout["digester"][0]+F.m.species_index["XB_H"]
print("PATCHED", float(p.dynamic_sensitivity(output_fn=lambda s: s.state[-1][i:i+1], t_span=(0., 15.), wrt=["asm1.bH"])[0, 0]), "RIGHT -3027.23; colours", p._colored._adjoint_builder[1])
