import warnings
exec(open('plant1.py').read().split('c=lambda')[0])
print('want 0.36 g C/g (iC 0.03 mol/g, 12 g/mol)')
i=0
def t(e,u='mol/g',extra='  r: {value: 1000.0, units: "-"}\n  f: {value: 2.0, units: "-"}',spu='g_COD/m3'):
    global i; i+=1; p=d/f's{i}.yaml'; p.write_text(mm(e,u,extra,spu))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: v=float(aquakin.load_model_from_file(p).composition()['A']['C'])
        except Exception as x: v=type(x).__name__+str(x)[:150]
    print(f'{e:22}{u:10}',v,'WARN' if w else '-', str(w[0].message)[60:200] if w else '')
for e in ('0.001*12*iC','12*0.001*iC','iC*12*0.001','2*6*iC','6*iC*2','(24/2)*iC','(12/1000)*iC','iC*(12/1000)','iC/(1/12)','12/1*iC','12*iC/r','12*iC/f*f','f*6*iC','f*iC','12*(iC/1000)','M*iC/1000','1000*M*iC/1000','12*iC*r/1000','iC/1000*12','(iC)*12'): t(e)
for e in ('0.001*12*iC','M*iC*1000','12*iC/r','M*iC/r'): t(e,'mmol/g')
