from s4 import *
import sys
low={'asm1.muA':0.5,}; dec={'asm1.bA':0.15}
C={'mu':dict(par=low),'bA':dict(par=dec),'both':dict(par={**low,**dec}),'ideal':dict(ideal=True),'cod24':dict(ratio=2.4),'nohold':dict(holdup=False),'reps3':dict(reps=3)}
print(aquakin.load_model('asm1',parameter_set='bsm').parameter_set)
for c in sys.argv[2:]:
    for nm,a in (('const',constant()),('do',dosp()),('abac',abac())):
        if nm in sys.argv[1].split(','): score(nm+' '+c,a,**C[c])
