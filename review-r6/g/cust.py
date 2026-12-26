"""custom models: asm1 in kg/m3 (whole), and asm1 + one organism XB_X, + mol/m3 simple."""
import aquakin, yaml, re
from pathlib import Path
D=Path(__file__).parent/'models'; D.mkdir(exist_ok=True)
# ASM1 with an extra organism (a slow heterotroph on SS)
(D/'asm1x.yaml').write_text('''model:
  name: asm1x
  extends: asm1
  description: ASM1 with a second heterotroph
species:
- {name: XB_X, units: g_COD/m3, default_concentration: 100.0, composition: {COD: 1.0, N: i_XB}, phase: particulate}
reactions:
- name: growth_X
  rate: "2.0 * [SS]/(20.0+[SS]) * [SO]/(0.2+[SO]) * [XB_X]"
  stoichiometry: {XB_X: 1.0, SS: "-1.0/Y_H", SO: "-(1.0-Y_H)/Y_H", SNH: "-i_XB"}
- name: decay_X
  rate: "0.2 * [XB_X]"
  stoichiometry: {XB_X: -1.0, XS: "1.0 - f_P", XP: f_P, XND: "i_XB - f_P*i_XP"}
''')
(D/'kg.yaml').write_text('''model:
  name: kgm
species:
- {name: SO, units: kgO2/m3, default_concentration: 0.002, composition: {COD: -1.0}, phase: soluble}
- {name: SS, units: kgCOD/m3, default_concentration: 0.06, composition: {COD: 1.0}, phase: soluble}
- {name: XB, units: kgCOD/m3, default_concentration: 2.0, composition: {COD: 1.0}, phase: particulate}
conditions:
- {name: T, units: K, default: 293.15}
parameters:
  mu: {value: 4.0, units: "1/d"}
  KS: {value: 0.01, units: kgCOD/m3}
  KO: {value: 0.0002, units: kgO2/m3}
  b: {value: 0.3, units: "1/d"}
  Y: {value: 0.67, units: "-"}
reactions:
- name: growth
  rate: "mu*[SS]/(KS+[SS])*[SO]/(KO+[SO])*[XB]"
  stoichiometry: {XB: 1.0, SS: "-1.0/Y", SO: "-(1.0-Y)/Y"}
- name: decay
  rate: "b*[SO]/(KO+[SO])*[XB]"
  stoichiometry: {XB: -1.0, SO: -1.0}
''')
if __name__=='__main__':
    for f in ('asm1x','kg'):
        try: m=aquakin.load_model_from_file(str(D/f'{f}.yaml')); print(m.name,m.species,m.species_units)
        except Exception as x: print(f,'ERR',x)
