import re,sys,glob,os
done=set(open('seen.txt').read().split()) if os.path.exists('seen.txt') else set()
for f in sorted(glob.glob('logs/*.log'),key=os.path.getmtime):
    n=os.path.basename(f)
    if n in done: continue
    done.add(n)
    s=open(f,errors='replace').read()
    if not re.search(r'\d+ (failed|error)',s.splitlines()[-1] if s else ''): 
        continue
    print('=====',n,s.splitlines()[-1])
    parts=re.split(r'\n_{3,} (.+?) _{3,}\n',s.split('short test summary')[0])
    for name,body in zip(parts[1::2],parts[2::2]):
        E=[l[1:].strip() for l in body.splitlines() if l.startswith('E ')]
        loc=[l for l in body.splitlines() if re.match(r'\S+\.py:\d+: in',l)]
        print('--',name[:110],'|',(loc[-1] if loc else '')[:90]); print('     ',' / '.join(E)[:420])
    if len(parts)<2: print(s[-900:])
open('seen.txt','w').write(' '.join(done))
