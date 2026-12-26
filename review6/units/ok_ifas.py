"""IFAS: (1) steady flux closed form (first-order, slab with boundary layer) on three clocks; (2) growing film: inventory by hand."""
from common import *
import common
def model(rate_unit,scale):
    y=(common.Y%(20.0*scale,0.0)).replace("d-1",rate_unit).replace("0.0, 1000.0","0.0, 100000.0")
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(y); f.close(); return aquakin.load_model_from_file(f.name)
D,L,Lb,Db=8e-5,5e-4,1e-4,1.2e-4; V,Q,AV=100.,1000.,300.*.5; k=20.
phi=L*np.sqrt(k/D); K=D/L*phi*np.tanh(phi); kL=Db/Lb; J=1/(1/K+1/kL)
right=100/(1+V/Q*(k+AV*J))
for clock,per in (("d",1),("h",1/24),("min",1/1440)):
  for ru,sc in(("d-1",1.),("h-1",1/24.),("s-1",1/86400.)):
    m=model(ru,sc)
    p=Plant("p",time_unit=clock); 
    p.add_unit(IFASUnit("u",m,V,["in"],300.,.5,L,n_layers=30,diffusivity=D,boundary_layer=Lb,boundary_diffusivity=Db,conditions={"T":293.15},biofilm_initial=jnp.zeros(5)))
    p.add_influent("in",InfluentExpression(m,Q=Q*per,composition={"A":100.},time_unit=clock),to="u.in")
    r=p.steady_state(); print(clock,ru,"GOT",float(p.states_by_unit(r.state)["u"][0]),"RIGHT",right)
G="""
model: {name: grow, version: "1.0", description: g, references: []}
species:
  - {name: S, description: s, units: gCOD/m3, default_concentration: 20.0, phase: soluble, composition: {COD: 1.0}}
  - {name: P, description: p, units: gP/m3, default_concentration: 5.0, phase: soluble, composition: {P: 1.0}}
  - {name: XB, description: b, units: gCOD/m3, default_concentration: 200.0, phase: particulate, composition: {COD: 1.0, P: 0.01}}
  - {name: XI, description: i, units: gCOD/m3, default_concentration: 50.0, phase: particulate, composition: {COD: 1.0}}
  - {name: XPP, description: pp, units: gP/m3, default_concentration: 10.0, phase: particulate, composition: {P: 1.0}}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - {name: growth, description: g, rate: "mu*[S]/(Ks+[S])*[XB]", parameters: {mu: {value: 6.0, units: d-1, bounds: [0,100]}, Ks: {value: 4.0, units: gCOD/m3, bounds: [0,100]}}, stoichiometry: {S: -1, P: -0.01, XB: 1}}
  - {name: decay, description: d, rate: "b*[XB]", parameters: {b: {value: 1.0, units: d-1, bounds: [0,100]}}, stoichiometry: {XB: -1, XI: 0.3, S: 0.7, P: 0.01}}
  - {name: up, description: u, rate: "q*[P]/(1+[P])*[XB]", parameters: {q: {value: 0.05, units: d-1, bounds: [0,100]}}, stoichiometry: {P: -1, XPP: 1}}
"""
f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(G); f.close(); g=aquakin.load_model_from_file(f.name)
comp={"COD":np.array([1,0,1,1,0.]),"P":np.array([0,1,.01,0,1.])}
def grow(**kw):
    p=Plant("p",time_unit="d"); n=kw.pop("n",5)
    u=IFASUnit("u",g,V,["in"],300.,.5,3e-4,n_layers=n,diffusivity=D,conditions={"T":293.15},dynamic_thickness=True,biofilm_density=1e4,**kw)
    p.add_unit(u); p.add_influent("in",InfluentExpression(g,Q="1000*(1+0.5*sin(2*pi*t))",composition={"S":"150+100*step(t-1)-200*step(t-2.5)","P":"8","XPP":1.,"XB":5.}),to="u.in")
    t=jnp.asarray(np.unique(np.concatenate([np.linspace(0,4,4001),[1-1e-9,2.5-1e-9]])))
    s=p.solve((0.,4.),t_eval=t,rtol=1e-8,atol=1e-9); y=np.asarray(s.state); T=np.asarray(t)
    Qi=1000*(1+.5*np.sin(2*np.pi*T)); S=150+100.*(T>=1)-200.*(T>=2.5)
    Ci=np.stack([np.maximum(S,0),8+0*T,5+0*T,0*T,1+0*T],1); o=p.stream(s,"u.out")
    for c,w in comp.items():
        inv=lambda r: V*(r[:5]@w)+V*AV*r[-1]/n*(r[5:5+5*n].reshape(n,5)@w).sum()
        a=np.trapezoid(Qi*(Ci@w),T); b=np.trapezoid(np.asarray(o.Q)*(np.asarray(o.C)@w),T); h=inv(y[-1])-inv(y[0])
        print(kw,n,c,"in",a,"out",b,"held",h,"GOT closure",(a-b-h)/a, "Lf",y[0,-1],y[-1,-1], "dens",y[-1][5:5+5*n].reshape(n,5)[:,2:4].sum(1)[[0,-1]])
    print("   mass_balance:",[l for l in p.mass_balance(s).summary().splitlines()[2:5]])

grow(detachment_rate=150.);grow(detachment_law="balance",advection_scheme="limited",n=8,matrix_diffusivity=1e-7);grow(detachment_law="linear",detachment_rate=.3,n=1);grow(detachment_law="constant",detachment_rate=0.,n=3)
