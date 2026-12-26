"""A study feeds an influent from its own table (documented: 'The table replaces the whole feed'), on a flowsheet
whose influent is a pattern with named constants. RIGHT: it runs (as it does for a pattern without constants)."""
from tiny import *
from aquakin.plant import *
import aquakin.study as S, tempfile
warnings.simplefilter('ignore')
for const in (False,True):
    d=tempfile.mkdtemp(); p=Plant('x',time_unit='d')
    p.add_unit(CSTRUnit('tank',aquakin.load_model('asm1'),volume=10.,input_port_names=['a'],conditions={'T':293.15}))
    m=aquakin.load_model('asm1')
    p.add_influent('feed',InfluentExpression(m,Q='Q0*(1+0.1*sin(2*pi*t))' if const else '10*(1+0.1*sin(2*pi*t))',composition={'SS':50.},constants={'Q0':10.} if const else None),to='tank.a')
    p.to_spec(d+'/flowsheet.yaml'); open(d+'/storm.csv','w').write('t,Q,SS\n0,10,40\n1,20,30\n')
    try:
        f=S.create_study(d,'storm',{'kind':'simulate','influents':{'feed':'storm.csv'},'time':{'t_span':[0.,1.],'t_eval':[0.,1.]}}); st=S.run_study(f)
        print('constants' if const else 'plain','GOT',st.state,S.read_results(f,'streams',columns=['feed.Q'])['columns'],'RIGHT fresh, Q 10 -> 20')
    except Exception as e: print('constants' if const else 'plain','GOT',type(e).__name__,e,' RIGHT fresh')
