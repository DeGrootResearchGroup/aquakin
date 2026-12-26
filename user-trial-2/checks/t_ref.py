import sys; sys.path.insert(0,'/opt/trial/hidden')
from asm1_ref import *
# BSM1 with ideal clarifier cross-check vs library
p=par(); c=vec(SI=30,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7)
pl=Plant([1000,1000,1333,1333,1333],18446,385,55338,p,kla=[0,0,240,240,84],sat=8.,fns=0.002)
r=pl.run(lambda t:(18446.,c),300); y=r.y[:,-1].reshape(5,13)
print({n:round(v,4) for n,v in zip(N,y[-1])})
import aquakin; from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model('asm1'); P=build_bsm1(m,use_takacs=False,params=None) if 0 else build_bsm1(m,use_takacs=False)
P.add_influent('feed',m.influent({'SI':30.0,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.0},Q=18446.))
s=P.steady_state(params=m.default_parameters()) ; print({k:round(float(v),4) for k,v in P.named_state(s.state)['tank5'].items()})
