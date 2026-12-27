import faulthandler; faulthandler.dump_traceback_later(60)
from st2 import *
w=sys.argv[1]
if w=='two': check("two tanks in series, both full",two(),4.,["s1.volume","s2.volume","s1.output_flow","f.amp","f.q0"],[("s1","V"),("s2","V"),("s1","A"),("s2","A"),("down","A")])
if w=='loop': p=loop(); print([n for n in p.parameter_names()]); check("level control in a recycle loop",p,1.7,["st.volume","st.level_gain","st.level_setpoint","f.amp","f.q0"],[("st","V"),("st","A"),("t","A")])
if w=='loopfull':
    p=loop(); p.units['st'].output_flow_bias=5.; p.units['st'].level_gain=.5; check("weak level control in a loop, fills",p,1.7,["st.volume","st.level_gain","f.amp","f.q0"],[("st","V"),("st","A"),("t","A")])
