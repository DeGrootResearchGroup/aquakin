import json,re,sys
d=json.JSONDecoder(); s=open("all.json").read(); i=0; L=[]
while i<len(s):
    while i<len(s) and s[i].isspace(): i+=1
    if i>=len(s): break
    o,i=d.raw_decode(s,i); L+=o
print(len(L))
for q in sys.argv[1:]:
    print("##",q)
    for x in L:
        t=x["title"]+"\n"+(x["body"] or "")
        m=re.search(q,t,re.I|re.S)
        if m: print(f"#{x['number']} {'PR' if 'pull_request' in x else 'IS'} {x['state']} {x['title'][:95]} :: {t[max(0,m.start()-40):m.end()+60]!r}"[:260])
