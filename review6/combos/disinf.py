"""UV + chlorine contact with varying flow, on day and hour clocks.
RIGHT: UV fluence I*V/Q(s)/d10 logs; CT = residual*T10, residual from dR/dt=Q/V(dose-R)-k R integrated by scipy."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from scipy.integrate import solve_ivp
m=mod('asm1')
for tu,f in (('d',1.),('h',24.)):
    p=aquakin.Plant('p',time_unit=tu); p.add_unit(UVUnit('uv',m,volume=.05,intensity=10.,d10=5.,inlet_density=1e6,uvt=60.,uvt_ref=70.)); p.add_unit(ChlorineContactUnit('cl',m,volume=20.,dose=5.,ct_per_log=4/1440.*f,decay_rate=20./f,baffling_factor=.4))
    p.add_influent('f',InfluentExpression(m,Q=f'(1000+300*sin(2*pi*t/{f}))/{f}',composition=FEED,time_unit=tu),to='uv'); p.connect('uv','cl')
    s=p.solve((0.,f),jnp.linspace(0,f,9),rtol=1e-9); t=np.asarray(s.t)/f; Q=1000+300*np.sin(2*np.pi*t)
    r=solve_ivp(lambda x,R:(1000+300*np.sin(2*np.pi*x))/20*(5-R)-20*R,(0,1),[0.],t_eval=t,rtol=1e-10,atol=1e-10).y[0]
    uvI=[10*(60/70)**1, ]; dose=10*.05/Q*86400
    print(tu,'uv logs GOT',6-np.log10(np.asarray(p.stream(s,'uv.out').org))); print(' no-uvt RIGHT',dose/5, 'ratio',(6-np.log10(np.asarray(p.stream(s,'uv.out').org)))/(dose/5))
    print(' cl logs GOT',np.log10(np.asarray(p.stream(s,'uv.out').org)/np.asarray(p.stream(s,'cl.out').org)),'RIGHT',r*.4*20/Q*1440/4)
