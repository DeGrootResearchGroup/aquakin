import cure; from why import why; from scope import *
def go1():
    m=load_model("ozone_bromate"); te=np.linspace(60,3600,40)
    for lab,ex in {"O3 rises from 0":{"Br-":"1e-6","C_T":"1e-3","O3":"1e-8*max(t-600,0)"},"O3 on/off":{"Br-":"1e-6","C_T":"1e-3","O3":"5e-5*step(sin(0.004*t))"}}.items():
        why("ozone "+lab,lambda:tank(m,ex,3600.,te,1.,V=300.,unit="s"),((1e-4,None),(1e-6,None)))
    m=load_model("uv_h2o2"); why("uv target pulses",lambda:tank(m,{"H2O2":"1e-4","target":"1e-7*step(sin(0.004*t))"},3600.,te,1.,V=300.,unit="s"),((1e-4,None),(1e-6,None)))
go1()
