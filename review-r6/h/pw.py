import glob,aquakin,warnings
for f in sorted(glob.glob('old/examples/plantwide/models/*.yaml')+['old/examples/ozone_demand.yaml','old/aquakin/projects/bsm2/models/asm1_bsm2.yaml']+glob.glob('pkg060/aquakin/models/*.yaml')):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=aquakin.load_model_from_file(f);r='ok'
        except Exception as e: r=type(e).__name__+' '+' '.join(str(e).split())[:330]
    print(f.split('/',1)[1],r,sorted({str(x.message)[:140] for x in w if 'unclosed' not in str(x.message)})[:3])
