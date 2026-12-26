import json
a=json.load(open('s_old.json'));b=json.load(open('s_new.json'));print(a['_file'],b['_file'],len(a),len(b))
for k,v in a.items():
    if k not in b: print('GONE',k);continue
    w=b[k]
    if v==w or v is None or w is None: continue
    if not isinstance(v,list) or not isinstance(w,list): print('CONST',k,v,w);continue
    on=[p[0] for p in v];nn=[p[0] for p in w];msg=[]
    gone=[x for x in on if x not in nn]
    if gone: msg.append('removed %s'%gone)
    ps=[p[0] for p in v if p[1].startswith('POSITIONAL')];pn=[p[0] for p in w if p[1].startswith('POSITIONAL')]
    if pn[:len(ps)]!=ps: msg.append('POSITION %s'%([ (i,x,y) for i,(x,y) in enumerate(zip(ps,pn+[None]*9)) if x!=y][:2]))
    dn={p[0]:p[2] for p in w}
    for p in v:
        if p[0] in dn and dn[p[0]]!=p[2]: msg.append(f'default {p[0]}: {p[2]} -> {dn[p[0]]}')
    for p in w:
        if p[0] not in on and p[2]=='<req>' and not p[1].startswith('VAR'): msg.append('new required '+p[0])
    if msg: print(k,'|',' ; '.join(msg)[:600])
