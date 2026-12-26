"""Two tanks in a recycle loop: pump flow = law of a noisy lagged sensor on A in tank 2 + a played-back record; day and hour clocks, records in minutes.
RIGHT: the same ODEs written by hand and integrated by scipy LSODA with max_step below the sample spacing."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; from scipy.integrate import solve_ivp
m=aquakin.load_model_from_file(os.path.join(os.path.dirname(os.path.abspath(__file__)),'decay2.yaml'))
rng=np.random.default_rng(1); tn=np.linspace(0,1,49); vn=rng.normal(0,2,49); tr=np.array([0,.3,.301,.35,.351,.7,1.]); vr=np.array([500,500,3000,3000,500,100,900.])
for tu,f in (('d',1.),('h',24.)):
    p=aquakin.Plant('p',time_unit=tu)
    p.add_unit(aquakin.CSTRUnit('t1',m,50.,['f','r'],conditions={'T':293.15})); p.add_unit(aquakin.CSTRUnit('t2',m,80.,['i'],conditions={'T':293.15})); p.add_unit(MixerUnit('mx',['a','b'],m)); 
    p.add_unit(SetpointSplitter('sp',m,{},remainder_port='out',flow_signals={'r':'Qr'}))
    p.add_unit(Sensor('se',model=m,measured='A',signal_name='Am',tau=.01*f,order=2,out_min=0.,out_max=100.,noise=NoiseRecord(tn*f,vn))); p.add_unit(RecordedSignal('rec',signal_name='log',record=SignalRecord(tr*f,vr/f)))
    p.add_unit(ExpressionController('ec',signal_name='Qr',law=f'clip(log + {20/f}*(Am-10),0,{4000/f})'))
    p.add_influent('feed',InfluentExpression(m,Q=f'(1000+500*sin(2*pi*t/{f}))/{f}',composition={'A':f'40+20*step(t-{.5*f})'},time_unit=tu),to='t1.f'); p.connect('t1','t2'); p.connect('t2','mx.a'); p.add_influent('side',InfluentExpression(m,Q=50./f,composition={'A':100.},time_unit=tu),to='mx.b'); p.connect('mx','sp'); p.connect('sp.r','t1.r'); 
    p.add_unit(MixerUnit('sink',['x'],m)); p.connect('sp.out','sink.x'); p.connect('mx.out','se.measured') if False else p.connect('t2.out','se.measured')
    te=np.linspace(0,1,41); s=p.solve((0.,f),jnp.asarray(te*f),rtol=1e-9,balance=True)
    def rhs(t,y):
        a1,b1,a2,b2,l1,l2=y; Am=np.clip(l2+np.interp(t,tn,vn),0,100); Qr=np.clip(np.interp(t,tr,vr)+20*(Am-10),0,4000); Q=1000+500*np.sin(2*np.pi*t); cf=40+20*(t>=.5)
        q2=Q+Qr; qm=q2+50; am,bm=(q2*a2+50*100)/qm,q2*b2/qm
        return [(Q*(cf-a1)+Qr*(am-a1))/50-2*a1,(Q*(0-b1)+Qr*(bm-b1))/50+2*a1,q2*(a1-a2)/80-2*a2,q2*(b1-b2)/80+2*a2,(a2-l1)/.01,(l1-l2)/.01]
    out=[np.zeros(6)]
    ed=np.unique(np.round(np.r_[te,tr,tn,.5],12))
    y=np.zeros(6); R=[y]
    for a,b in zip(ed[:-1],ed[1:]):
        g=solve_ivp(rhs,(a,b-1e-13),y,rtol=1e-9,atol=1e-10,method='LSODA'); y=g.y[:,-1]
        if np.any(np.isclose(b,te)): R.append(y)
    R=np.array(R); G=np.concatenate([np.asarray(s.unit_state('t1')),np.asarray(s.unit_state('t2')),np.asarray(s.unit_state('se'))],1)
    print(tu,'max abs diff',np.abs(G-R).max(0),'scale',np.abs(R).max(0),p.mass_balance(s)['COD'])
