import warnings; warnings.simplefilter("ignore")
import aquakin; from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model("asm1"); p=build_bsm1(model=m)
p.add_influent("feed",m.influent({"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.},Q=18446.),to="inlet_mix.fresh"); p.to_spec("1966u/old_code.yaml")
