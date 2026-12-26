"""Why steady_state of the 4-layer asm1 IFAS with a DO loop does not converge: the deep layers' XS (free to change) grows without limit.
RIGHT: net XS formation in each layer by hand from ASM1: (1-fp)(bH XBH + bA XBA) - hydrolysis, at the state found; hydrolysis is saturated in XS
and limited by the O2/NO3 reaching the layer, so dXS/dt stays > 0 however long the run: no steady state exists. Long dynamic solves confirm."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ifas_steady_which import build,m,x,np,jnp,aquakin,kd
import warnings; warnings.simplefilter('ignore')
for lab,a in (('DO loop',aquakin.Aeration(do_setpoint=2.)),('kLa 100',aquakin.Aeration(kla=100.))):
    p=build(None,a); s=p.solve((0.,8000.),jnp.array([0.,50.,200.,1000.,3000.,8000.]),integrator=aquakin.IntegratorConfig(colored_jacobian=False)); nm=[n for n in p.state_names()['tank']]; ix={n:i for i,n in enumerate(nm)}; st=np.asarray(s.unit_state('tank'))
    print(lab); q=dict(zip(m.parameters,np.asarray(m.default_parameters()))) 
    for t,r in zip(s.t,st): print('  t %6.0f SS %.4f SNH %.4f SNO %.4f'%(float(t),r[x['SS']],r[x['SNH']],r[x['SNO']]),'film XS',[round(float(r[ix[f'film{k}.XS']])) for k in(1,2,3,4)],'film SO/SNO',[(round(float(r[ix[f'film{k}.SO']]),4),round(float(r[ix[f'film{k}.SNO']]),4)) for k in(1,4)])
    r=st[-1]; dy=np.asarray(p.derivative(s.state[-1]))[:len(nm)]
    P={k.split('.')[-1]:v for k,v in q.items()}
    for k in(3,4):
        c=lambda n:max(r[ix[f'film{k}.{n}']],0.); fp=P.get('f_P',P.get('fP',.08)); XBH=c('XB_H')
        prod=(1-fp)*(P['bH']*XBH+P['bA']*c('XB_A')); rt=c('XS')/XBH; hyd=P['kh']*rt/(P['KX']+rt)*(c('SO')/(P['KOH']+c('SO'))+P['etah']*P['KOH']/(P['KOH']+c('SO'))*c('SNO')/(P['KNO']+c('SNO')))*XBH
        print('  layer',k,'dXS/dt GOT',dy[ix[f'film{k}.XS']],'by hand',prod-hyd,'(formed',prod,'hydrolyzed',hyd,'max possible with acceptor',P['kh']*XBH,')')
