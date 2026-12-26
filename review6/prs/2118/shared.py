import warnings; warnings.simplefilter("ignore")
import aquakin, copy, pickle, jax.numpy as jnp, numpy as np, dataclasses, sys
sys.path.insert(0,"2118")
from settler_edit import plant, xi, LayeredSettling
from aquakin.plant import InterfaceSettling
from aquakin.plant.spec import spec_fingerprint
print(aquakin.__file__); d=lambda p:round(xi(p),5); h=lambda p:round(xi(p,1.),5)
L=lambda **k:LayeredSettling(area=250.,**k)
print("reference built alone d,h",d(plant(L())),h(plant(L(),"h")))
for tag,k in (("both left out",{}),("remix given",dict(remix_rate=1000.))):
    s=L(**k); a=plant(s,"d"); b=plant(s,"h"); print(tag,"d,h,d,h",d(a),h(b),d(a),h(b))
    s=L(**k); a=plant(s,"h"); b=plant(s,"d"); print(tag,"h,h,d,h,d",h(a),h(a),d(b),h(a),d(b))
    a.units["sbr"].decant_flow=150.; b.units["sbr"].decant_flow=3600.; x=(d(b),h(a),d(b)); print("   other setting changed on both: d,h,d",x,"fresh:",end=" ")
    q=plant(L(**k),"d"); q.units["sbr"].decant_flow=3600.; r=plant(L(**k),"h"); r.units["sbr"].decant_flow=150.; print(d(q),h(r))
s=L(); a=plant(s,"d"); d(a); s.v_settle=s.v_settle; b=plant(s,"h"); print("read & assign back, then h,d",h(b),d(a), type(s.v_settle).__name__)
s=L(); a=plant(s,"d"); d(a); s.v_settle=s.v_settle*1; b=plant(s,"h"); print("times 1 (user's 100): h",h(b),"; built with 100 on h",h(plant(L(v_settle=100.),"h")))
s=L(v_settle=100.); a=plant(s,"d");b=plant(s,"h"); print("user value 100 d,h,d",d(a),h(b),d(a),"attr",s.v_settle)
for c,f in (("d",d),("h",h)):
    p=plant(L(),c); s0=p.to_spec(); f0=spec_fingerprint(s0); f(p); s1=p.to_spec(); f1=spec_fingerprint(s1); print(c,"spec same",s0==s1,"fingerprint same",f0==f1, f1[:12], s1["units"]["sbr"]["settling"] if isinstance(s1["units"],dict) else "")
s=L(); a=plant(s,"d"); d(a); s2=copy.deepcopy(s); s3=pickle.loads(pickle.dumps(s)); print("deepcopied settler on h",h(plant(s2,"h")),"pickled",h(plant(s3,"h")),"replace",h(plant(dataclasses.replace(s),"h")),"orig d",d(a))
try:
    p=plant(L(),"h"); h(p); q=copy.deepcopy(p); q.units["sbr"].settling.v_settle=200/24; print("deepcopied plant edit",h(q),"orig",h(p),"expect",h(plant(L(v_settle=200/24),"h")))
except Exception as e: print("deepcopy plant",type(e).__name__,str(e)[:200])
s=L(); a=plant(s,"d"); d(a); s.v_settle=None; print("reset to None",d(a)); s.v_settle=200.; print("200:",d(a)); s.v_settle=None; print("None again",d(a))
i=InterfaceSettling(v_settle=100.,area=250.); a=plant(i,"d"); x=d(a); i.remix_rate=5.; print("interface remix edit on own object",x,d(a),"built",d(plant(InterfaceSettling(v_settle=100.,area=250.,remix_rate=5.),"d")))
