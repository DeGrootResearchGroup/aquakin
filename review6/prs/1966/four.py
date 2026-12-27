exec(open("1966/pre.py").read()); from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS as S19
o=plain.default_parameters(); print([(plain.parameters[i],float(o[i]),S19.get(plain.parameters[i]),r) for i,t,r,c in plain.temperature_corrections])
