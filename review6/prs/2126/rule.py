"""WRONG clocks: models whose right clock is known, most with an unreadable unit. Run on any tree:
   bash rn.sh 2126 rule.py          the tree as it is
   bash rn.sh 2126 rule.py emulate  each unreadable unit replaced by '-' (the author's coming rule, WITHOUT its light exception)
WRONG = a clock that is not the right one (worst); NONE = no clock. RIGHT is the time the user meant, written beside each."""
from cases import Y,K; import warnings,tempfile,os,sys; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__)
from aquakin.utils.units import parse_units
def tu(y):
    p=os.path.join(tempfile.mkdtemp(),"m.yaml"); h=open(p,"w"); h.write(y); h.close()
    try: return str(aquakin.load_model_from_file(p).time_unit)
    except Exception as e: return "ERR "+str(e)[-120:]
G={"G":("1/s",50.)}; I={"I":("umol/m2/s",100.)}; k0=("k*[A]",K("1/d"))
D={
"theta dimensionless":([("k*theta*[A]",{"k":(1.,"1/d"),"theta":(1.,"dimensionless")})],None,"d"),
"theta fraction":([("k*theta*[A]",{"k":(1.,"1/d"),"theta":(1.,"fraction")})],None,"d"),
"k 'per day' * shear G param 1/s":([("k*G*[A]",{"k":(1.,"per day"),"G":(50.,"1/s")})],None,"d"),
"k 'per day' * shear G condition 1/s":([("k*{G}*[A]",{"k":(1.,"per day")})],G,"d"),
"k 'per day'*G cond, beside a 1/d decay":([("k*{G}*[A]",{"k":(1.,"per day")}),k0],G,"d"),
"k '1/dy' * light cond":([("k*{I}*[A]",{"k":(1.,"1/dy")})],I,"d"),
"k '1/dy' * light cond, beside 1/d decay":([("k*{I}*[A]",{"k":(1.,"1/dy")}),k0],I,"d"),
"k 'per day' * v/vr, vr 'm per s'":([("k*v/vr*[A]",{"k":(1.,"per day"),"v":(1.,"m/s"),"vr":(1.,"m per s")})],None,"d"),
"k 1/d * v/vr, vr 'm per s'":([("k*v/vr*[A]",{"k":(1.,"1/d"),"v":(1.,"m/s"),"vr":(1.,"m per s")})],None,"d"),
"k1 'per day'*k2 1/h/k3 'per hour'":([("k1*k2/k3*[A]",{"k1":(1.,"per day"),"k2":(1.,"1/h"),"k3":(1.,"per hour")})],None,"d"),
"k1 1/d*k2 1/h/k3 'per hour'":([("k1*k2/k3*[A]",{"k1":(1.,"1/d"),"k2":(1.,"1/h"),"k3":(1.,"per hour")})],None,"d"),
"(k1 'per day' + k2 1/h)":([("(k1+k2)*[A]",{"k1":(1.,"per day"),"k2":(1.,"1/h")})],None,"mixed"),
"mu 1/d light Monod, KI uE":([("mu*{I}/(KI+{I})*[A]",{"mu":(1.,"1/d"),"KI":(1.,"uE/m2/s")})],I,"d"),
"mu 1/d light Steele, Io uE":([("mu*{I}/Io*exp(1-{I}/Io)*[A]",{"mu":(1.,"1/d"),"Io":(1.,"uE/m2/s")})],I,"d"),
"mu '1/dy' light Steele, Io uE":([("mu*{I}/Io*exp(1-{I}/Io)*[A]",{"mu":(1.,"1/dy"),"Io":(1.,"uE/m2/s")})],I,"d"),
"mu '1/dy' light Monod, KI ok":([("mu*{I}/(KI+{I})*[A]",{"mu":(1.,"1/dy"),"KI":(1.,"umol/m2/s")})],I,"d"),
"mu 1/d, I and Io both uE":([("mu*{I}/Io*[A]",{"mu":(1.,"1/d"),"Io":(1.,"uE/m2/s")})],{"I":("uE/m2/s",1.)},"d"),
"alpha*I, alpha 'gC/gChl/d/(uE/m2/s)'":([("al*{I}*[A]",{"al":(1.,"gC/gChl/d/(uE/m2/s)")})],I,"d"),
"kLa 1/d*KH 'M per Pa'*p Pa":([("kLa*KH*pg",{"kLa":(1.,"1/d"),"KH":(1.,"M per Pa"),"pg":(1.,"Pa")})],None,"d"),
"kLa 'per day'*KH*p Pa":([("kLa*KH*pg",{"kLa":(1.,"per day"),"KH":(1.,"mol/L/Pa"),"pg":(1.,"Pa")})],None,"d"),
"kLa 'per day'*KH 'M per Pa'*p Pa":([("kLa*KH*pg",{"kLa":(1.,"per day"),"KH":(1.,"M per Pa"),"pg":(1.,"Pa")})],None,"d"),
"mu 'per day'*I W/m2/Io 'watt/m2'":([("mu*{I}/Io*[A]",{"mu":(1.,"per day"),"Io":(1.,"watt/m2")})],{"I":("W/m2",1.)},"d"),
"mu 1/d*I W/m2/Io 'watt/m2'":([("mu*{I}/Io*[A]",{"mu":(1.,"1/d"),"Io":(1.,"watt/m2")})],{"I":("W/m2",1.)},"d"),
"q 'gCOD/gVSS.dd' * D/Dref h":([("q*D/Dr*[A]",{"q":(1.,"gCOD/gVSS.dd"),"D":(1.,"1/h"),"Dr":(1.,"per hr?")})],None,"d"),
"flow 'm3 per h' / V":([("{Qg}/V*[A]",{"V":(1.,"m3")})],{"Qg":("m3 per h",1.)},"h"),
"flow 'm3 per h' / V * k 1/d*tau d":([("{Qg}/V*k*tau*[A]",{"V":(1.,"m3"),"k":(1.,"1/d"),"tau":(1.,"d")})],{"Qg":("m3 per h",1.)},"h"),
"flow 'm3 per h' / V beside 1/d decay":([("{Qg}/V*[A]",{"V":(1.,"m3")}),k0],{"Qg":("m3 per h",1.)},"mixed"),
"kf m/h * area 'm2 per m3'":([("kf*av*[A]",{"kf":(1.,"m/h"),"av":(1.,"m2 per m3")})],None,"h"),
"kf 'm per h' * D m2/s / D0 'm2 per s'":([("kf*av*D/Dz*[A]",{"kf":(1.,"m per h"),"av":(1.,"1/m"),"D":(1.,"m2/s"),"Dz":(1.,"m2 per s")})],None,"h"),
"eta 'foo'/tau d":([("eta/tau*[A]",{"tau":(1.,"d"),"eta":(1.,"foo")})],None,"d"),
"stick prob 'frac' * v m/h / H":([("k*v/H*[A]",{"k":(1.,"frac"),"v":(1.,"m/h"),"H":(1.,"m")})],None,"h"),
}
def fix(rx,cond):
    f=lambda u:"-" if u and parse_units(u) is None else u
    return [(r,{n:(v,f(u)) for n,(v,u) in ps.items()}) for r,ps in rx],{n:(f(u),v) for n,(u,v) in (cond or {}).items()}
em="emulate" in sys.argv; bad=0
for n,(rx,c,t) in D.items():
    g=tu(Y(*fix(rx,c))) if em else tu(Y(rx,c))
    f="WRONG" if g!="None" and g!=t else "NONE" if g=="None" and t!="mixed" else "ok"; bad+=f=="WRONG"
    print(f"{f:6s}{n:44s} GOT {g:5s} RIGHT {t}",flush=True)
print("WRONG clocks:",bad)
