import time; t0=time.time()
import aquakin, jax.numpy as jnp
from aquakin.plant import SetpointSplitter, IdealClarifier
print("import",time.time()-t0)
model=aquakin.load_model("asm1")
def build(SRT,T,V=500.,Q=1000.,cap=1.0,do=2.0):
    p=aquakin.Plant("as",time_unit="d")
    p.add_unit(aquakin.CSTRUnit("tank",model,volume=V,input_port_names=["feed","ras"],conditions={"T":293.15},aeration=aquakin.Aeration(do_setpoint=do)))
    p.add_unit(SetpointSplitter("waste",model,{"was":V/SRT},remainder_port="to_clarifier"))
    p.add_unit(IdealClarifier("settler",model,underflow_Q=Q,capture_efficiency=cap))
    p.add_influent("feed",model.influent({"SI":30.,"SS":100.,"XI":25.,"XS":125.,"SNH":40.,"SND":2.,"XND":5.,"SALK":8.},Q=Q),to="tank.feed")
    p.connect("tank","waste"); p.connect("waste.to_clarifier","settler"); p.connect("settler.underflow","tank.ras")
    p.effluent_endpoint="settler.overflow"
    p.register_stream("effluent","settler.overflow"); p.register_stream("wastage","waste.was")
    p.set_temperature(T); return p
if __name__=="__main__":
    p=build(8.,10.); print(p.check().summary()); print(p.parameter_names()); print(p.state_names())
    for SRT,T in [(8,10),(5.5,10),(5.0,10),(4.7,10),(4.0,10)]:
        t=time.time(); p=build(float(SRT),T); ss=p.steady_state()
        s=p.named_state(ss.state)["tank"]
        print(SRT,T,ss.converged,ss.method,ss.iterations,ss.residual,{k:round(v,3) for k,v in s.items()},round(time.time()-t,1))
        sol=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1.,3),y0=ss.state)
        m=p.sludge_age(sol); print(m.SRT, sol.stream("effluent").C_named("SNH"),round(time.time()-t,1))
    print(m.summary())
