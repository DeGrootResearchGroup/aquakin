from st import *
p=two(); print([n for n in p.parameter_names()])
if "two" in sys.argv: check("two tanks in series, both full",two(),4.,["s1.volume","s2.volume","s1.output_flow","s2.output_flow","f.amp","f.q0"],[("s1","V"),("s2","V"),("s1","A"),("s2","A"),("down","A")])
if "day" in sys.argv:
    check("fills and empties daily (touches full)",base(V=40.,amp=.9,f0=.6),3.3,["st.volume","st.output_flow","f.amp","f.q0"],[("st","V"),("st","A"),("down","A")])
