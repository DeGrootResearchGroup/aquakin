exec(open("r1.py").read().split("d=proj(\"a\"")[0].replace('"w1"','"w7"'))
# size of the KeyError-free old behaviour, 0.6.0 frozen studies of an own model without a temperature; ug/L profile with 2 free
d=proj("a",m="m",src="models/m.yaml",c="A: 20.0",x=", conditions: {T: 293.15}")
t=np.linspace(.05,1.5,15); A=5*(1-np.exp(-4*t)); tab=lambda h,v:"t,"+h+"\n"+"\n".join(f"{a},{b}" for a,b in zip(t,v))
fl=(d/"flowsheet.yaml"); fl.write_text(fl.read_text().replace("Q: 100.0, composition: {A: 20.0}","Q: 'Q0', composition: {A: 20.0}, constants: {Q0: 100.0}"))
for h,v in (("effluent.Asum [kg/m3]",A*1e-3),("effluent.Asum",A)):
    n="p"+str(len(h)); s=st(d,n,dict(kind="profile",free=["m.d.k","feed.Q0"],profile="m.d.k",grid=[1.0,2.0,3.0,4.0,6.0],parameters={"m.d.k":2.0},observables=[dict(stream="effluent",channels=["Asum = [A]"])],data="data.csv",sigma=0.1),data=tab(h,v))
    try: run_study(s); print(h,{k:v for k,v in study_results(s)["summary"].items() if k not in("t",)}); print((s/"results/profile.csv").read_text())
    except Exception as e: print(h,type(e).__name__,str(e)[:300])
