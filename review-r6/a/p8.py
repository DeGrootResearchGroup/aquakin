from lib import *
H="""
model: {{name: c}}
{top}
species:
  - {{name: SS, units: {us}, composition: {{COD: 1.0}}}}
  - {{name: SO, units: {uo}, composition: {{COD: -1.0}}}}
  - {{name: SN, units: {un}, composition: {{N: {cn}}}}}
  - {{name: XB, units: {ux}, composition: {{COD: {cx}, N: {nx}}}}}
parameters:
  Y: {{value: 0.5, units: '-'}}
  i: {{value: 0.08, units: {ui}}}
  mu: {{value: 1, units: 1/d}}
reactions:
  - name: g
    rate: "mu*[XB]"
    stoichiometry: {st}
"""
def h(**k):
    a=dict(top="",us="g_COD/m3",uo="g_O2/m3",un="g_N/m3",ux="g_COD/m3",cn=1.0,cx=1.0,nx="i",ui="g_N/g_COD",st="{SS: -2, XB: 1, SO: -1, SN: -0.08}"); a.update(k); return H.format(**a)
f=lambda m:(np.asarray(m.compute_stoich(m.default_parameters())).tolist(),"COD/N viol:",m.check_conservation(), m.check_units())
show("ok",h(),f)
show("tiny viol 0.05%",h(st="{SS: -2, XB: 1, SO: -1, SN: -0.0800399}"),f)
show("viol 1%",h(st="{SS: -2, XB: 1, SO: -1, SN: -0.0808}"),f)
show("auto numeric",h(nx=0.08,top="conserved_for: [COD, N]",st="{SS: -2, XB: 1, SO: auto, SN: ?}"),f)
show("auto sym",h(nx=0.08,top="conserved_for: [COD, N]",st="{SS: -1/Y, XB: 1, SO: auto, SN: auto}"),f)
show("auto kg biomass",h(nx=0.08,ux="kg_COD/m3",top="conserved_for: [COD, N]",st="{SS: -2000, XB: 1, SO: auto, SN: auto}"),f)
show("auto molar N, content 14",h(nx=0.08,un="mol/m3",cn=14.0,top="conserved_for: [COD, N]",st="{SS: -1/Y, XB: 1, SO: auto, SN: auto}"),f)
show("auto mmol/L N, content 14",h(nx=0.08,un="mmol/L",cn=14.0,top="conserved_for: [COD, N]",st="{SS: -1/Y, XB: 1, SO: auto, SN: auto}"),f)
show("auto kmol/m3 N",h(nx=0.08,un="kmol/m3",cn=14.0,top="conserved_for: [COD, N]",st="{SS: -1/Y, XB: 1, SO: auto, SN: auto}"),f)
show("auto unknown quantity",h(nx=0.08,top="conserved_for: [COD, Nitrogen]",st="{SS: -2, XB: 1, SO: auto, SN: -0.5}"),f)
show("auto expr content",h(top="conserved_for: [COD, N]",st="{SS: -2, XB: 1, SO: auto, SN: auto}"),f)
show("auto mg/L vs g/L blank unit",h(nx=0.08,ux="gVSS/L",cx=1.42,top="conserved_for: [COD]",st="{SS: -2000, XB: 1, SO: auto, SN: -0.08}"),f)
show("auto dup quantity",h(nx=0.08,top="conserved_for: [COD, COD]",st="{SS: -1/Y, XB: 1, SO: auto, SN: auto}"),f)
show("auto coef w/o unused conserved_for",h(top="conserved_for: [CODD]"),f)
show("g_N/kg_COD param",h(ui="g_N/kg_COD"),lambda m:m.composition())
show("mg_N/g_COD param",h(ui="mg_N/g_COD"),lambda m:m.composition())
show("comp quantity case",h(cn="1.0, n: 1.0"),f)
show("comp true",h(cn="true"),f)
show("comp '1,0'",h(cn="'1,0'"),f)
show("comp null",h(cn="null"),f)
show("comp frac",h(cn="14/14"),lambda m:m.composition())
show("comp local param",h(nx="mu"),lambda m:m.composition())
# denit
Q="""
model: {name: dn}
species:
  - {name: SS, units: g_COD/m3, composition: {COD: 1.0}}
  - {name: NO3, units: %s, composition: {COD: %s, N: %s}, nitrogen_form: oxidized}
  - {name: XB, units: g_COD/m3, composition: {COD: 1.0}}
parameters: {Y: {value: 0.5, units: "-"}, mu: {value: 1, units: 1/d}}
reactions: [{name: g, rate: "mu*[XB]", stoichiometry: {SS: "-1/Y", XB: 1, NO3: %s}}]
"""
g=lambda m:(m.check_conservation(),m.check_nitrogen())
# electrons accepted 1 gCOD -> /2.857 N
show("denit g",Q%("g_N/m3",-64/14,1.0,-1/(40/14)),g)
show("denit g 2.86",Q%("g_N/m3",-4.57,1.0,-1/2.86),g)
show("denit mol",Q%("mol/m3",-64.0,14.0,-1/40),g)
show("denit wrong(4.57)",Q%("g_N/m3",-64/14,1.0,-1/(64/14)),g)
