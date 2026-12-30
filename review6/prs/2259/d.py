exec(open("2261/a.py").read().split('t={"s.a"')[0])
t={"s.a":.75,"s.b":.2}; g=[.65,.7,.75,.8,.85,.9,1.]; S=lambda *b:aquakin.OptimizerConfig(starts=[{"s.a":.3,"s.b":x} for x in b])
for tag,kw in (("no starts",{}),("starts b .3 and .05",dict(optimizer=S(.3,.05))),("starts, cold",dict(optimizer=S(.3,.05),sweep=aquakin.SweepConfig(warm_start=False))),("starts, logit",dict(optimizer=S(.3,.05),transforms={"s.b":"logit"})),("starts, gauss newton",dict(optimizer=aquakin.OptimizerConfig(method="gauss_newton",starts=[{"s.b":.3},{"s.b":.05}])))):
  prof(tag,t,g,noise=.05,sigma=.05,**kw)
