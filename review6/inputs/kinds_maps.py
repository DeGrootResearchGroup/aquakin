"""As kinds_roundtrip.py, for dict / list / choice / nested settings edited in place."""
import sys; av=sys.argv[1:]; sys.argv=['x']
exec(open('kinds_roundtrip.py').read().split("bad=0")[0])
from aquakin.plant import Aeration
AS=['XS','XI','XB_H','XB_A','XP']
def setk(name,k,v):
    def f(u): getattr(u,name)[k]=v
    return f
CASES={
 'clarifier':[('X_threshold',{'settling_params':dict(v0=474.0,vmax=250.0,rh=0.000576,rp=0.00286,fns=0.00228,X_threshold=100.)},setk('settling_params','X_threshold',100.)),
   ('v0',{'settling_params':dict(v0=400.0,vmax=250.0,rh=0.000576,rp=0.00286,fns=0.00228,X_threshold=3000.)},setk('settling_params','v0',400.)),
   ('tss_factors',{'tss_factors':{'XS':.9,'XI':.75,'XB_H':.75,'XB_A':.75,'XP':.75,'XND':0.}},setk('tss_factors','XS',.9)),
   ('particulate_species',{'particulate_species':AS},lambda u:setattr(u,'particulate_species',AS)),
   ('interface_flux',{'interface_flux':'takacs'},lambda u:setattr(u,'interface_flux','takacs')),
   ('composition_mode',{'composition_mode':'lumped_tss'},lambda u:setattr(u,'composition_mode','lumped_tss')),
   ('soluble_holdup',{'soluble_holdup':True},lambda u:setattr(u,'soluble_holdup',True)),
   ('underflow_expr',{'underflow_Q':'1000+100*t'},lambda u:setattr(u,'underflow_Q','1000+100*t')),
   ('tss_per_model',{'tss_factors_per_model_unit':True},lambda u:setattr(u,'tss_factors_per_model_unit',True)),
 ],
 'primary_clarifier':[('settling_species',{'settling_species':AS},lambda u:setattr(u,'settling_species',AS)),('fps',{'f_PS':'0.01+0.1*t'},lambda u:setattr(u,'f_PS','0.01+0.1*t'))],
 'ideal_clarifier':[('part',{'particulate_species':AS},lambda u:setattr(u,'particulate_species',AS))],
 'thickener':[('settl',{'settling_species':AS},lambda u:setattr(u,'settling_species',AS)),('tss',{'tss_species':AS[:3]},lambda u:setattr(u,'tss_species',AS[:3]))],
 'splitter':[('r',{'output_port_ratios':{'out1':.2,'out2':.8}},lambda u:u.output_port_ratios.update(out1=.2,out2=.8))],
 'setpoint_splitter':[('f',{'output_port_flows':{'set':77.}},lambda u:u.output_port_flows.update(set=77.))],
 'cstr':[('T',{'conditions':{'T':283.15}},lambda u:u.conditions.update(T=283.15)),('kla',{'aeration':{'kla':50.,'alpha':.6}},lambda u:setattr(u,'aeration',Aeration(kla=50.,alpha=.6)))],
 'mbr':[('p',{'particulate_species':AS},lambda u:setattr(u,'particulate_species',AS))],
 'activated_sludge_tank':[('T',{'conditions':{'T':283.15}},lambda u:u.conditions.update(T=283.15))],
 'digester':[('T',{'conditions':{'T':303.15}},lambda u:u.conditions.update(T=303.15))],
 'headspace_digester':[('T',{'conditions':{'T':303.15,'pH':7.1}},lambda u:u.conditions.update(T=303.15))],
}
bad=0
for kind,cs in CASES.items():
  if av and kind not in av: continue
  for clock in 'dh':
    base={**BUILDABLE[kind],**EX.get(kind,{})}
    r0=reading(mk(kind,base,clock))
    for n,ch,ed in cs:
        rf=reading(mk(kind,{**base,**ch},clock))
        p=mk(kind,base,clock); reading(p)
        try:
            ed(p._unit_groups['u'].group if 'u' in p._unit_groups else p.units['u']); re=reading(p)
        except Exception as e: print(kind,clock,n,'edit fails:',type(e).__name__,str(e)[:120]); bad+=1; continue
        rt=reading(Plant.from_spec(p.to_spec()))
        for l,a,b in (('edit!=fresh',re,rf),('edit!=its spec',re,rt)):
            s=same(a,b)
            if s: print(kind,clock,n,l,s); bad+=1
        if not same(r0,rf): print('  ',kind,clock,n,'no effect')
print('GOT mismatches',bad,'RIGHT 0')
