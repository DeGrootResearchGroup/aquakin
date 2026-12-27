import warnings; warnings.simplefilter("ignore")
import aquakin,sys,pathlib,shutil,jax.numpy as jnp; from aquakin.plant.bsm import build_bsm1; from aquakin.study.templates import new_project
print(aquakin.__file__); D=pathlib.Path("1966/v6"); shutil.rmtree(D,ignore_errors=True); D.mkdir(); m=aquakin.load_model("asm1"); FEED={"SI":30.0,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.0}
for n,T in (("noT",None),("T15",288.15)):
    p=build_bsm1(m); p.add_influent("feed",m.influent(FEED,Q=18446.,**({} if T is None else {"T":T}))); p.to_spec(D/f"{n}.yaml"); s=p.steady_state(); print(n,p.named_state(s.state)["tank5"]["SNH"])
new_project("1966/v6/proj","bsm1")
