import ast,glob,importlib,collections
miss=collections.defaultdict(list)
for f in glob.glob('old/tests/**/*.py',recursive=True):
    for n in ast.walk(ast.parse(open(f).read())):
        if isinstance(n,ast.ImportFrom) and n.module and n.level==0 and n.module.startswith('aquakin'):
            for a in n.names:
                try:
                    m=importlib.import_module(n.module)
                    if not hasattr(m,a.name): importlib.import_module(n.module+'.'+a.name)
                except Exception as e: miss[(n.module,a.name)].append(f[10:]+(':top' if n.col_offset==0 else ''))
for k,v in miss.items(): print(k,v)
