"""Parameter sets loaded on variants that restate units; expected by hand."""
import warnings,tempfile,aquakin
from pathlib import Path
print(aquakin.__file__)
d=Path(tempfile.mkdtemp())
def go(tag,text,pset,names,**extra):
    f=d/f'{tag}.yaml'; f.write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=aquakin.load_model_from_file(f,parameter_set=pset); 
            print(tag,{n:float(m.default_parameters()[m.param_index[f'{m.name}.{n}' if f'{m.name}.{n}' in m.param_index else n]]) for n in names})
        except Exception as e: print(tag,type(e).__name__,str(e)[:300])
        for x in w: print('   W',str(x.message)[:420])
H="extends: asm1\nmodel: {name: %s}\nparameters:\n"
go('h',H%'h'+"  muA: {value: 0.03, units: '1/h'}\n  bH: {value: 1e-6, units: '1/s'}\n",'petersen_2002_zele',['muA','bH','muH'])
print('  want muA',0.31/24,'bH',0.5/86400,'muH 2.8')
go('kg',H%'kg'+"  KS: {value: 0.02, units: 'kg_COD/m3'}\n  KNH_A: {value: 1000., units: 'mg_N/m3'}\n  Y_H: {value: 0.67, units: '-'}\n",'petersen_2002_zele',['KS','KNH_A','Y_H']); print('  want .015 1000 .67')
go('mol',H%'mol'+"  KNH_A: {value: 0.07, units: 'mol/m3'}\n  KOH: {value: 0.006, units: 'mol/m3'}\n  KNO: {value: 0.03, units: 'mol_N/m3'}\n",'petersen_2002_zele',['KNH_A','KOH','KNO'])
import yaml
b=yaml.safe_load((Path(aquakin.__file__).parent/'models/asm1.yaml').read_text())['parameters']
print({k:v.get('units') for k,v in b.items()})
for u in ('-','','1','dimensionless','g_COD/g_COD','gCOD/gCOD','%','mg_COD/g_COD'):
    go('y'+str(abs(hash(u))),H%'y'+"  Y_H: {value: 0.67, units: '%s'}\n"%u,'petersen_2002_zele',['Y_H']); print('   ^',repr(u))
for n,u in (('KS','mg/L'),('KS','gCOD/m3'),('KS','g/m3'),('KS','mg_COD/L'),('muH','d^-1'),('muH','day-1'),('muH','1/day'),('muH','h-1'),('KOH','g_O2/m3'),('KOH','g/m3'),('KNO','g/m3'),('ka','m3/g_COD/d'),('ka','m3/(gCOD.d)'),('ka','L/mg/h'),('kh','1/d'),('kh','1/h')):
    go('k',H%'k'+"  %s: {value: 1.0, units: '%s'}\n"%(n,u),'bsm',[n]); print('   ^',n,u,'was',b[n].get('units'))
# chain of three with intermediate unit
(d/'c1.yaml').write_text(H%'c1'+"  muH: {value: 0.25, units: '1/h'}\n"); go('c2',"extends: c1.yaml\nmodel: {name: c2}\nparameters:\n  muH: {value: 7e-5, units: '1/s'}\n",'bsm',['muH']); print('  want',4/86400)
go('c3',"extends: c2.yaml\nmodel: {name: c3}\nparameters:\n  muA: 0.5\n",'bsm',['muH','muA'])
go('tud',"extends: asm2d_tud\nmodel: {name: tud}\nparameters:\n  qAc: {value: 0.4, units: 'g_COD/g_COD/h'}\n",'van_veldhuizen_1999',['qAc']); print('  want',9.67/24)
