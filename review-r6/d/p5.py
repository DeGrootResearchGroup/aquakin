import aquakin,glob,numpy as np
from aquakin.plant import bsm,read_influent_table
a=aquakin.load_model('asm1')
R='/home/user/aquakin/'
import os
f=[p for p in glob.glob(R+'aquakin/**/dry_weather.csv',recursive=True) if 'bsm1' in p][0]
t=read_influent_table(f,a); b=bsm.load_bsm1_influent('dry',a)
print(t.t.shape,b.t.shape,[float(np.max(np.abs(np.interp(b.t,t.t,np.array(t.C)[:,i])-np.array(b.C)[:,i]))) for i in range(13)], float(np.max(np.abs(np.interp(b.t,t.t,t.Q)-b.Q))))
