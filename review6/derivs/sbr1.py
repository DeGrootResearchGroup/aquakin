from harness import *
warnings.simplefilter("ignore")
from tests import conftest as CF
sbrm=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml')
make=CF.make_small_sbr_plant.__wrapped__(sbrm) if hasattr(CF.make_small_sbr_plant,'__wrapped__') else CF.make_small_sbr_plant.__pytest_wrapped__.obj(sbrm)
import tests.integration.test_operating_parameters as T
def names(pl): return [n for n in pl.parameter_names() if not n.endswith(".T")]
pls={"batch":make("batch",initial_fraction=0.45),"storage":make("storage",initial_fraction=0.45),"cont":make("continuous",initial_fraction=0.45),"aer":T._aerated_sbr(sbrm,initial_fraction=0.45)}
if __name__=="__main__":
  for k,pl in pls.items():
      nm=names(pl)
      print(k,nm,[float(pl.default_parameters()[pl.parameter_index(n)]) for n in nm])
      compare(pl,nm,(0.0,60.0),[0.0,3.,13.0,22.,30.,60.0],label=k,routes=("fwd",),rt=1e-9,verbose=True)
