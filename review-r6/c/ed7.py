from h import *
import yaml, traceback, time, aquakin, numpy as np
exec(open('ed4.py').read().split('def newparam')[0].split('import yaml, traceback, time')[1])
def zones_sim():
    d=tank('at2'); e=ed(d/'flowsheet.yaml'); e.on_dropped({'kind':'activated_sludge_tank','position':{'x':0,'y':0}}); u=e.state.selected
    e.on_remove({'nodes':['tank'],'edges':[]}); e.on_connect({'source':'feed','sourceHandle':'out','target':u,'targetHandle':'in'}); sel(e,u); e.apply_form(setr(e,stream__out='effluent'))
    print('before Simulate: form zones',show(e)['zones'],'| Checks:',e._check_plant()['error']); e.publish()
    e.simulate(); 
    for _ in range(300):
        if e.state.results_open: break
        time.sleep(.5)
    print('msg',e.state.message,'results',[(r['channel'],r['values']) for r in e.state.results_measured['rows']]); print('file zones',yaml.safe_load((d/'flowsheet.yaml').read_text())['units'][u]['zones'])
def partial_maps():
    w=InProcessWorker()
    base=dict(kind='clarifier',name='c',base_dir=None,model_files={})
    for extra in ({},{'settling_params':{'v0':500.0}},{'settling_params':{'V0':500.0}},{'tss_factors':{'XS':0.8}},{'particulate_species':['XS','XI']}):
        st=dict(model='asm1',area=1500.0,height=4.0,underflow_Q=18831.0,**extra); print(extra,w.request('check_unit',settings=st,**base))
        from aquakin.plant.takacs import TakacsClarifier
        try:
            u=TakacsClarifier('c',aquakin.load_model('asm1'),**{k:v for k,v in st.items() if k!='model'}); print('   ',u.settling_params,u.tss_factors)
        except Exception as x: print('   ERR',str(x)[:300])
for f in (zones_sim,partial_maps): T(f)
