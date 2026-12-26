import re,glob
for f in glob.glob('old/tests/**/*.*',recursive=True)+glob.glob('old/docs/*.md')+glob.glob('old/examples/*'):
    if not f.endswith(('.py','.yaml','.md')): continue
    s=o=open(f).read()
    def a(m):
        u='degC' if re.search(r'default: (\d+)',m.group(0)) and float(re.search(r'default: ([\d.]+)',m.group(0)).group(1))<100 else 'K'
        return m.group(0).replace('name: T,','name: T, units: '+u+',')
    s=re.sub(r'\{name: T,(?![^}]*units)[^}]*\}',a,s)
    s=re.sub(r'(?m)^( *)- name: T *\n(?!(?:\1  .*\n)*?\1  units)',r'\1- name: T\n\1  units: K\n',s)
    s=s.replace('{"name": "T", "default": 293.15}','{"name": "T", "default": 293.15, "units": "K"}')
    if s!=o: open(f,'w').write(s); print(f)
