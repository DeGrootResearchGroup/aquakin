"""A content divided by the molar mass, or 12*iC/1000 with iC in mol/g."""
exec(open('plant1.py').read().split('c=lambda')[0])
c=lambda m:float(m.composition()['A']['C'])
for e,right in (('iC/12',0.36),('12*iC/1000',0.36),('12*iC',0.36)):
    go(e.replace('/','_').replace('*','x'),mm(e,'mol/g'),c); print('    RIGHT (g C/g, iC = 0.03 mol/g, 12 g/mol)',right,'or a warning')
