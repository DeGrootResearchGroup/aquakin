"""editor: place every kind on a plant whose units run model M; what does aquakin say and which species-naming defaults apply?"""
from h import *
import cust, sys
from aquakin.plant.catalog import unit_kinds
FIX=dict(volume='1000',area='1500',height='4',underflow_Q='500',target_tss_percent='5',full_volume='1000',decant_flow='100',specific_surface_area='500',fill_fraction='0.4',biofilm_thickness='0.0005',intensity='10',d10='10',dose='5',ct_per_log='10',threshold='100',tau='0.1',signal_name='x',setpoint='1',Kp='1',Ti='1',Tt='1',offset='1',out_min='0',out_max='1',Q_permeate='100',Q_waste='10',law='1',flow='1')
for m in ['asm1','asmn_n2o','asm2d','asm2d_tud','asm3','asm3_biop','wats_sewer','adm1','precipitation_struvite_calcite','ozone_bromate']:
    print('\n####',m)
    d=W/f'pl_{m}'; shutil.rmtree(d,ignore_errors=True); d.mkdir()
    e=ed(); e.state.spec_path=str(d/'flowsheet.yaml')
    e.on_dropped({'kind':'influent','position':{'x':0,'y':0}}); f=e.state.selected
    r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='model'][0]; e.reshape_form(r,i,m)
    for k in ['cstr','activated_sludge_tank','mbr','ifas','sbr','digester','headspace_digester','clarifier','primary_clarifier','ideal_clarifier','thickener']:
        try:
            e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); u=e.state.selected
            r=rows(e)
            for x in r:
                if x['key'] in FIX and x['value'] in ('',None): x['value']=FIX[x['key']]
                if x['key']=='overflow_Q': x['value']=''
            e.apply_form(r); s=e.doc.units[u].settings; er=e.state.sel_errors
            if any(x['key']=='aeration.mode' for x in r):
                r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='aeration.mode'][0]; e.reshape_form(r,i,'do_setpoint'); 
                try: ap(e,u,aeration__value='2')
                except AssertionError: pass
            s=e.doc.units[u].settings
            print(k,{a:s[a] for a in s if 'species' in a or 'tss' in a or a in('model','conditions','aeration')},'\n      errs',er or None,'CHECK',str(e._check_unit(u))[:230])
        except Exception as x: print(k,'EXC',type(x).__name__,str(x)[:200])
