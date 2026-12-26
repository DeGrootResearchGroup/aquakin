import aquakin,sys,glob,os,json,warnings
import numpy as np
warnings.simplefilter('ignore')
base=os.path.dirname(aquakin.__file__); out={}
for p in sorted(glob.glob(base+'/models/*.yaml')):
    n=os.path.basename(p)[:-5]
    m=aquakin.load_model(n); c=m.default_conditions()
    d={}
    for tag,dT in (('def',0),('T+5',5)):
        cc=c.with_(T=float(np.ravel(c.fields['T'])[0])+dT) if 'T' in c.fields else c
        d[tag]=dict(zip(m.species,map(float,m.dCdt(m.default_concentrations(),m.default_parameters(),cc.fields,0))))
    d['C0']=dict(zip(m.species,map(float,m.default_concentrations())))
    d['p']=dict(zip(m.parameters,map(float,m.default_parameters())))
    d['cond']={k:float(np.ravel(v)[0]) for k,v in c.fields.items()}
    out[n]=d
json.dump(out,open(sys.argv[1],'w'))
