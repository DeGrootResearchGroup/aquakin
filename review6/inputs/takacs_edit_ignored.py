"""BSM1 with the Takacs clarifier: settings assigned after the plant is built. docs/custom_flowsheets.md: 'assign a unit's setting ...
The next solve uses the plant as it then is'. RIGHT: the steady state of the plant built from the edited plant's own spec (Plant.from_spec
builds the unit anew, so it takes the setting); v0 edited the same way agrees."""
from tiny import *
from aquakin.plant.bsm import *
from aquakin.plant import Plant
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); FEED=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def mk(): p=build_bsm1(a,use_takacs=True); p.add_influent('feed',a.influent(FEED,Q=18446.)); return p
def res(p):
    r=p.steady_state(y0=bsm1_warm_start(p)); s=p.outputs_at(0.,r.state)
    f=p.units['clarifier'].tss_factors; w=np.array([f.get(x,0.) for x in a.species]); return bool(r.converged),'effluent TSS %.3f RAS TSS %.1f'%tuple(float(w@np.asarray(s[('clarifier',o)].C)) for o in('overflow','underflow'))
print('as built',res(mk()))
def e1(c): c.feed_layer=2
def e2(c): c.settling_params['X_threshold']=500.
def e3(c): c.settling_params['v0']=300.
def e4(c): c.tss_factors.update(XS=1.2,XI=1.2,XB_H=1.2,XB_A=1.2,XP=1.2)
for n,e in (('feed_layer=2',e1),('X_threshold=500',e2),('tss_factors 1.2',e4),('v0=300',e3)):
    p=mk(); e(p.units['clarifier']); print(n,'GOT',res(p),'RIGHT',res(Plant.from_spec(p.to_spec())))
