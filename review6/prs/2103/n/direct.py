"""A feed piped straight into the digester through ASM1toADM1. Its model has the name of the plant's asm1 (i_XB .06) but lists its parameters in another order / unit.
RIGHT by hand: N of the feed with i_XB = .06 = 331.0 g/m3 (the interface conserves N as i_XP = N_I)."""
exec(open("2103/n/h.py").read())
src=open("2103/n/itf.py").read(); exec(src[src.index("def nadm"):src.index("print(\"i_XP\"")])
def run(tag,own,plant_model,ta,R):
    def f():
        p=line(a=plant_model,ta=ta,direct=True,fm=own); g=rec(p)[("digester","feed")]; x=nadm(g,D,dN)
        s=p.solve((0,1.),t_eval=jnp.linspace(0,1,5),balance=True); mb=p.mass_balance(s); 
        return f"N into the digester GOT {x:.3f} RIGHT {R:.3f}; balance inflow N/Q {float(mb['N'].inflow)/170:.3f}, imbalance {float(mb['N'].relative_imbalance):+.2e}, COD {float(mb['COD'].relative_imbalance):+.2e}"
    tr(tag,f)
Rv=cp("asm1",values={"i_XB":.06},reverse=True); E1=cp("asm1",values={"i_XB":.06}); U=cp("asm1",values={"i_XB":60.},units={"i_XB":"g_N/kg_COD"}); M=cp("asm1","mine",values={"i_XB":.06})
run("same contents both, feed's list reversed",Rv,E1,E1,331.)
run("same contents both, feed's i_XB in g_N/kg_COD",U,E1,E1,331.)
run("same contents both, plant's list reversed",E1,Rv,E1,331.)
run("own name 'mine'",M,E1,E1,331.)
run("one object",E1,E1,E1,331.)
