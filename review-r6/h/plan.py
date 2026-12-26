import json,glob,re,collections,os
d=json.load(open('dur.json'));t=collections.Counter()
for k,v in d.items(): t[k.split('::')[0]]+=v
fs=[f[4:] for f in glob.glob('old/tests/*/**/test_*.py',recursive=True) if '/browser/' not in f and '/validation/' not in f]
meta=re.compile(r'spelling|size_limits|function_size|suppress|changelog|capability_probe|workflow|ci_|check_|patch_cov|mutant|mutation|mem_watch|jit_maps|session_start|update_golden|installer|script|docs_|claude|release|github|ratchet|test_integrity|packag|third_party|wheel|plugin|window|launcher|desktop')
rows=[]
for f in fs:
    s=open('old/'+f).read()
    priv=len(re.findall(r'from aquakin\S* import[^\n]*\b_[a-z]|aquakin\S*\._\w',s))
    rows.append((bool(meta.search(os.path.basename(f))),t[f],priv,f))
rows.sort()
print(sum(r[1] for r in rows if not r[0]),sum(1 for r in rows if not r[0]))
print('META',[r[3] for r in rows if r[0]])
for m,a,p,f in rows:
    if not m: print(round(a),p,f)
