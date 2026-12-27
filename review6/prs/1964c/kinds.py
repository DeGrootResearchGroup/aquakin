"""Every unit case of the operating-parameter tests: one short solve, a gradient; hashes; and through compile()."""
import warnings; warnings.simplefilter("ignore")
import sys,os,hashlib,numpy as np,jax,aquakin
R=os.path.dirname(os.path.dirname(aquakin.__file__)); sys.path.insert(0,R)
from tests.integration.test_operating_parameters import CASES
from aquakin.plant import Plant
h=lambda y:hashlib.sha256(np.asarray(y).tobytes()).hexdigest()[:12]
fx=[aquakin.load_model_from_file(R+"/tests/fixtures/"+n) for n in ("simple_model.yaml","stripped_gas_model.yaml")]+[aquakin.load_model(n) for n in ("asm1","adm1")]
for n,c in CASES.items():
    for m in fx:
        try: P=c.build(m); q=P.default_parameters(); y=P.solve((0.,.01)).state
        except Exception as e: continue
        g=lambda X:np.asarray(jax.grad(lambda z:X.solve((0.,.01),params=z).state[-1].sum())(q)); o=[n,h(y),h(g(P))]
        if hasattr(P,"compile"): C=P.compile(); print(*o,flush=True); print("   compiled",h(C.solve((0.,.01)).state)==o[1],h(g(C))==o[2],file=sys.stderr,flush=True)
        else: print(*o,flush=True)
        break
    else: print(n,"not built",flush=True)
