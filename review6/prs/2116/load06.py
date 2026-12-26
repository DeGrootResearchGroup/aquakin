import sys,glob,os,warnings,aquakin
from pathlib import Path
import yaml
print(aquakin.__file__)
from aquakin.schema.loader import load_model_from_file
root=Path(sys.argv[1])
for f in sorted(root.glob('*.yaml')):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=load_model_from_file(f); r='OK '
        except Exception as e: r='ERR '+str(e).replace('\n',' ')[:260]
    print(f.stem,r,[str(x.message)[:300] for x in w])
