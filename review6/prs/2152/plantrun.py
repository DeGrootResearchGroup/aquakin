"""asm3_2step plant whose tank and clarifier move to asm3_2step_comammox the way the editor does it: does XCMX stay; and A->B->A; a solid taken out; a changed factor; asm2d->asm1->asm2d."""
import warnings; warnings.simplefilter('ignore')
import aquakin,sys; from aquakin.plant import catalog; sys.path.insert(0,'.')
from aquakin_ui import forms
I=lambda n:catalog.model_info(n)
cat=[k for k in catalog.catalog()['kinds']] if hasattr(catalog,'catalog') else None
from aquakin.plant.catalog import unit_kind
import dataclasses
K=lambda k:[dataclasses.asdict(s) for s in unit_kind(k).settings]
def move(s,a,b,k='clarifier'): return forms.with_model(s,b,I(b),K(k),I(a))
def new(m,k='clarifier'):
    s={'model':m,'particulate_species':[x['name'] for x in I(m)['species'] if x.get('phase')=='particulate']}; return s|forms.settler_factors(s,K(k),I(m))
sh=lambda s:{k:s.get(k) for k in('particulate_species','tss_factors','tss_factors_per_model_unit') if s.get(k) is not None}
a=new('asm3_2step'); print('placed',sh(a)); b=move(a,'asm3_2step','asm3_2step_comammox'); print('moved, gains',set(b['particulate_species'])-set(a['particulate_species']),b['tss_factors'].get('XCMX'))
c=move(b,'asm3_2step_comammox','asm3_2step'); print('back equals first',sh(c)==sh(a))
t={**a,'particulate_species':[x for x in a['particulate_species'] if x!='XI']}; u=move(t,'asm3_2step','asm3_2step_comammox'); print('XI taken out stays out','XI' not in u['particulate_species'],'factors keys ok',set(u['tss_factors'])==set(u['particulate_species']))
f={**a,'tss_factors':{**a['tss_factors'],'XH':.5}}; g=move(f,'asm3_2step','asm3_2step_comammox'); print('changed factor kept',g['tss_factors']['XH'])
x=new('asm2d'); y=move(x,'asm2d','asm1'); z=move(y,'asm1','asm2d'); print('asm2d->asm1',sh(y)); print('->asm2d equals first',sh(z)==sh(x),{k:(sh(x)['tss_factors'].get(k),z['tss_factors'].get(k)) for k in x['tss_factors'] if x['tss_factors'].get(k)!=z['tss_factors'].get(k)})
one={'model':'asm1'}; q=move(one,'asm1','asm2d'); print('unset list asm1->asm2d',sh(q)); print('to a chemistry model',sh(move(a,'asm3_2step','ozone_bromate')))
for k in ('ideal_clarifier','primary_clarifier','thickener','mbr','sbr'):
    try: s={'model':'asm3_2step'}; print(k,{n:v for n,v in move(s,'asm3_2step','asm3_2step_comammox',k).items() if n!='model'})
    except Exception as e: print(k,type(e).__name__,str(e)[:150])
