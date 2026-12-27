exec(open("2077n/m.py").read())
p=build_bsm1_closed_loop(); s=p.to_spec(); open(sys.argv[1],"w").write(str(type(s))+"\n"+(s if isinstance(s,str) else __import__("pprint").pformat(s.model_dump() if hasattr(s,"model_dump") else s,width=100)))
