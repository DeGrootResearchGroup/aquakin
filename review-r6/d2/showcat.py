import json
c=json.load(open('cat.json'))
def show(ss,ind='  '):
    for s in ss:
        x={k:s[k] for k in('when','per_day','choices','required') if s.get(k)}
        print(ind+f"- {s['name']} [{s['type']}] def={str(s['default'])[:70]} {x if x else ''} :: {s['help']}")
        f=s.get('fields')
        if isinstance(f,list): show(f,ind+'     ')
        elif isinstance(f,dict):
            for k,v in f.items(): print(ind+'   *',k); show(v,ind+'     ')
for k in c['kinds']:
    print('###',k['kind'],k['summary'],k['exactly_one_of']); show(k['settings'])
print(json.dumps({k:c[k] for k in('stream_roles','plant_options')},indent=0,ensure_ascii=False))
