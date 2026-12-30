exec(open("1981n/b.py").read().split('ex("traced feed under jit"')[0])
def kla(v): p.units["aer"].aeration=Aeration(kla=v,do_sat=8.); return p.solve((0.,1.),t_eval=TT,y0=y,params=q0).state[-1]
ex("traced kLa setting",lambda:float(np.abs(np.asarray(jax.jit(kla)(90.))-np.asarray(kla(90.))).max())); p.units["aer"].aeration=Aeration(kla=120.,do_sat=8.); ex("  plant after it as before",lambda:np.array_equal(num(sv(p)),base))
ex("vmap over the feed",lambda:float(np.abs(np.asarray(jax.vmap(g)(jnp.array([500.,800.]))[1])-np.asarray(g(800.))).max())); p.influents["feed"]=fd; ex("  after",lambda:np.array_equal(num(sv(p)),base))
ex("steady, traced feed",lambda:(lambda h:float(np.abs(np.asarray(jax.jit(h)(800.))-np.asarray(h(800.))).max()))(lambda Q:(p.influents.__setitem__("feed",dataclasses.replace(fd,Q=fd.Q*0+Q)),p.steady_state(params=q0,y0=y,fallback=False,check_washout=False).state)[1])); p.influents["feed"]=fd
a1=aquakin.load_model("asm1"); ad=aquakin.load_model("adm1")
def dg(Top):
  z=Plant("d",time_unit="d"); z.add_unit(ADM1DigesterUnit("dig",ad,volume=3400.)); z.add_influent("f",ad.influent({"X_ch":5.,"S_cat":.02,"S_IN":.05},Q=100.,T=288.15),to="dig"); z.add_unit(CSTRUnit("rej",a1,50.,["in"],conditions={"T":293.15})); z.connect("dig","rej.in",translator=ADM1toASM1(ad,a1,T_op=Top)); return z.solve((0.,1.),t_eval=TT).state[-1]
ex("traced T_op of an interface",lambda:(float(np.abs(np.asarray(jax.jit(dg)(320.))-np.asarray(dg(320.))).max()),float(jax.grad(lambda t:dg(t)[-1])(310.)),float((dg(310.1)-dg(309.9))[-1]/.2)))
def rec(Top):
  z=Plant("d",time_unit="d"); z.add_unit(MixerUnit("mx",["a","b"],a1)); z.add_unit(CSTRUnit("t",a1,500.,["in"],conditions={"T":293.15})); z.add_unit(SetpointSplitter("s",a1,{"back":50.},"out")); z.add_unit(ADM1DigesterUnit("dig",ad,volume=3400.)); z.connect("mx.out","t.in"); z.connect("t.out","s.in"); z.connect("s.back","dig",translator=ASM1toADM1(a1,ad)); z.connect("dig","mx.b",translator=ADM1toASM1(ad,a1,T_op=Top)); z.add_influent("f",a1.influent(F,Q=100.),to="mx.a"); return z.solve((0.,1.),t_eval=TT).state[-1]
ex("  the same inside a recycle",lambda:float(np.abs(np.asarray(jax.jit(rec)(320.))-np.asarray(rec(320.))).max()))
