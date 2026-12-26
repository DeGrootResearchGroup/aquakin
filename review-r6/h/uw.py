import aquakin,warnings
warnings.simplefilter('ignore')
for f in('old/examples/plantwide/models/plantwide_nitrite.yaml','/home/user/aquakin/examples/plantwide/models/plantwide_nitrite.yaml'):
    m=aquakin.load_model_from_file(f)
    for w in m.check_units(): print(f[:20],str(w.detail)[:300],'...',str(w.detail)[-200:])
