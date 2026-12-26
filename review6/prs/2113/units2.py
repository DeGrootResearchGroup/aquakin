exec(open('units.py').read().split("H=")[0])
H="extends: asm1\nmodel: {name: %s}\nparameters:\n"; B=", bounds: [1.0e-9, 1.0e+9]}"
go('h',H%'h'+"  muA: {value: 0.03, units: '1/h'"+B+"\n  bH: {value: 1.0e-6, units: '1/s'"+B+"\n",'petersen_2002_zele',['muA','bH','muH']); print('  want muA',0.31/24,'bH',0.5/86400,'muH 2.8')
go('kg',H%'kg'+"  KS: {value: 0.02, units: 'kg_COD/m3'"+B+"\n  KNH_A: {value: 1000., units: 'mg_N/m3'"+B+"\n  i_XB: {value: 80., units: 'g_N/kg_COD'"+B+"\n  ka: {value: 0.002, units: 'm3/(kg_COD*h)'"+B+"\n  Y_A: {value: 0.24, units: 'kg_COD/kg_N'}\n  etag: {value: 80, units: '%'"+B+"\n",'bsm',['KS','KNH_A','i_XB','ka','Y_A','etag']); print('  want .01 1000 80',0.05*1000/24,'.24 80')
go('mol',H%'mol'+"  KNH_A: {value: 0.07, units: 'mol/m3'"+B+"\n  KOH: {value: 0.006, units: 'mol_O2/m3'"+B+"\n  KNO: {value: 0.03, units: 'mmol_N/L'"+B+"\n",'bsm',['KNH_A','KOH','KNO']); print('  not convertible: kept and named')
(d/'c1.yaml').write_text(H%'c1'+"  muH: {value: 0.25, units: '1/h'"+B+"\n"); go('c2',"extends: c1.yaml\nmodel: {name: c2}\nparameters:\n  muH: {value: 7.0e-5, units: '1/s'}\n",'bsm',['muH']); print('  want',4/86400)
go('c3',"extends: c2.yaml\nmodel: {name: c3}\nparameters:\n  muA: 0.5\n",'bsm',['muH','muA'])
go('tudT',"extends: asm2d_tud\nmodel: {name: tudT}\nparameters:\n  qAc: {value: 0.4, units: '1/h'}\n",'van_veldhuizen_1999',['qAc'])
m=aquakin.load_model_from_file(d/'tudT.yaml',parameter_set='van_veldhuizen_1999'); print(m.parameter_set.values['qAc'])
def fresh(f):
    print(f, aquakin.load_model_from_file(d/f"{f}.yaml",parameter_set='bsm').parameter_set) 
fresh('c3')
