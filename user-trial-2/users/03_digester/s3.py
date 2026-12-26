from scen import *
C,q=build(jnp.array(X["km_0.25"]),.25,"km",T=31.)
s=p.steady_state(params=q,design=D(250,C)); print(s.converged,s.method,outputs(s.state,q))
# shipped constants on my feed, 125 m3/d
q=jnp.asarray(P0); C=feed(*[float(v) for v in X["KS_10.0"][:3]],X["KS_10.0"][3]/100)
for Q in (125,165):
    s=p.steady_state(params=q,design=D(Q,C)); print("shipped",Q,outputs(s.state,q),pH(s.state,q))
