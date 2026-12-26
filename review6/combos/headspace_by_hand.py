"""HeadspaceDigesterUnit (plant-wide core model), varying feed, 35 and 50 C, day and hour clock: gas flow, pressure, methane from the saved states by hand.
RIGHT: p=G R T/M, water vapour 0.0313 bar exp(5290(1/298.15-1/T)), q=k_p(P-Patm) per day; heating rho cp Q (T-Tf)/3600."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *
c=aquakin.load_model_from_file('/home/user/aquakin/examples/plantwide/models/plantwide_core.yaml'); m=c
FE=dict(SF=300.,SA=300.,SI=100.,SNH4=40.,SIC=60.,XI=14000.,XS=22000.,XH=9000.,XAUT=500.,XPRO=1.,XAC=1.,XH2M=1.); SE={**FE,'XPRO':100.,'XAC':500.,'XH2M':200.}
Z={s:0. for s in c.species}; print(c.conditions if hasattr(c,'conditions') else '')
res={}
for tu,f,T in (('d',1.,308.15),('h',24.,308.15),('d',1.,318.15)):
    p=aquakin.Plant('d',time_unit=tu); p.add_unit(HeadspaceDigesterUnit('dig',c,volume=2000.,gas_volume=200.,conditions={'T':T,'pH':7.1}))
    p.add_influent('sl',InfluentExpression(c,Q=f'(100+30*sin(2*pi*t/{f}))/{f}',composition={**Z,**FE},T=290.15,time_unit=tu),to='dig')
    y=p.initial_state(); y=y.at[:c.n_species].set(c.concentrations({**Z,**SE})) if len(y)>=c.n_species else y
    s=p.solve((0.,8.*f),jnp.linspace(0,8*f,801),y0=y,balance=True); g=p.digester_gas(s); st=np.asarray(s.unit_state('dig')); n=c.n_species; names=p.state_names()['dig'][n:]; G=st[:,n:]
    R=8.314462618; MM={'H2':(16.,2.),'CH4':(64.,16.)}
    P=0.; mt=0
    for k,nm in enumerate(names):
        sp=nm.split('.',1)[1]; e=[x for x in p.units['dig']._gases if x.species==sp][0]; Mm={'CH4':64.,'H2':16.,'CO2':12.,'O2':32.,'N2':28.}[e.gas]; u=c.units_of(sp); Mm=1. if 'mol' in u else Mm; pk=G[:,k]/Mm*R*T; P=P+pk
        print('   ',e.gas,'p by hand bar',pk[-1]/1e5,'unit says',float(p.units['dig'].biogas(jnp.asarray(st[-1])).partial_pressures[e.gas])/1e5)
        if e.gas=='CH4': ch4k,Mc,pc=k,Mm,pk
        print('  ',nm,c.units_of(sp),e.gas,Mm)
    P=P+3130*np.exp(5290*(1/298.15-1/T)); q=np.maximum(0,P-101300)*5e4/1e5; t=np.asarray(s.t)/f
    print(tu,T,'fields',[k for k in vars(g)]); d=vars(g)
    print('  Q GOT',np.asarray(g.Q)[[100,-1]],'RIGHT (at atmospheric pressure, x P/Patm) per day',(q*P/101300)[[100,-1]]); print('  pCH4',np.asarray(g.p_ch4)[-1],pc[-1]/1e5,'CH4 kg/d GOT',np.asarray(g.ch4)[-1],'RIGHT',(q*G[:,ch4k]/Mc*16/1000)[-1])
    Q=100+30*np.sin(2*np.pi*t); print('  methane GOT',g.methane_production(),'RIGHT methane',np.trapezoid(q*G[:,ch4k]/Mc*16/1000,t)/8,'heating',np.trapezoid(Q,t)/8*1000*4.186*(T-290.15)/3600); print(p.mass_balance(s).summary())
