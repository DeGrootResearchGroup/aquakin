exec(open("2197/a.py").read().split('if __name__')[0])
P=["positive_log","logit","none"]
for tr in P: 
  for k in ({},{"loss":"nll","sigma":.01},{"loss":"nll","sigma":"estimate"}): fit(f"only a measured, a .8, {tr} {k}",{"s.a":.8,"s.b":.1},obs_ports=["sta"],transforms={"s.a":tr,"s.b":tr},laplace=False,**k)
