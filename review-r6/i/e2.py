from e1 import *
import warnings
def rm():
    for mn in ('asm1','asm2d','asm2d_tud','asm3_biop','asmn_n2o','adm1','ozone_bromate','wats_sewer'):
        m=aquakin.load_model(mn); ok=[]
        for s in m.species:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); r=check_model_edits(mn,None,{'remove':{'species':[s]}})
            if r['ok']: ok.append((s,[str(x.message)[:110] for x in w]))
        print(mn,len(ok),'of',m.n_species); [print('   ',x) for x in ok]
T(rm)
