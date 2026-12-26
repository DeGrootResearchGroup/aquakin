import sys; sys.argv=['x','none']; 
exec(open('kinds_roundtrip.py').read().split("bad=0")[0])
for c in 'dh':
    b={**BUILDABLE['uv'],**EX['uv']}; p=mk('uv',b,c); 
    s=p.outputs_at(0.0,p.initial_state()); print(c,s if not isinstance(s,dict) else {k:(float(v.Q),v.scalars) for k,v in s.items()})
