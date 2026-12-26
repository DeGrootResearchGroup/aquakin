"""run a doc page's python blocks; print stdout next to stated comments; also expression comments"""
import re,sys,io,os,ast,contextlib,tempfile,traceback,time,warnings
import aquakin
def blocks(txt):
    out=[];skip=False
    pat=re.compile(r'^(?:% ?skip: next.*|<!-- skip: next.*|```(\w+)?[^\n]*\n(.*?)^```)',re.S|re.M)
    pat=re.compile(r'(^% ?skip: next[^\n]*$|^<!-- skip: next[^\n]*$)|^( *)```(\w+)[^\n]*\n(.*?)^ *```',re.S|re.M)
    for m in pat.finditer(txt):
        if m.group(1): skip=True; continue
        if m.group(3) in('python','yaml'):
            out.append((m.group(3),m.group(4),skip and m.group(3)=='python',txt[:m.start()].count('\n')+1))
            if m.group(3)=='python': skip=False
    return out
def last_expr_comment(code):
    # yield (exprsrc, comment) for expression statements w/ trailing comment
    lines=code.split('\n')
    tree=ast.parse(code)
    return tree
page=sys.argv[1]
txt=open(page).read()
d=tempfile.mkdtemp(dir='.'); os.chdir(d)
ns={'__name__':'__main__'}
for k,(lang,code,skip,ln) in enumerate(blocks(txt)):
    if lang=='yaml':
        f=code.split('\n')[0]
        m=re.match(r'#\s*(\S+\.ya?ml)\s*$',f)
        if m:
            os.makedirs(os.path.dirname(m.group(1)) or '.',exist_ok=True); open(m.group(1),'w').write(code)
        continue
    if skip: print(f'--- L{ln} SKIPPED'); continue
    t=time.time()
    try:
        tree=ast.parse(code)
    except SyntaxError as e: print('--- L',ln,'syntax',e);continue
    srcl=code.split('\n')
    for node in tree.body:
        buf=io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                if isinstance(node,ast.Expr) :
                    v=eval(compile(ast.Expression(node.value),'x','eval'),ns)
                else:
                    exec(compile(ast.Module([node],[]),'x','exec'),ns); v=None
        except Exception as e:
            print(f'!!! L{ln} {type(e).__name__}: {str(e)[:300]}'); break
        s=buf.getvalue().rstrip()
        end=node.end_lineno
        trail=[]
        c=srcl[end-1].split('#',1)
        if len(c)>1: trail.append(c[1].strip())
        j=end
        while j<len(srcl) and srcl[j].startswith('#'): trail.append(srcl[j]); j+=1
        if s or (v is not None and trail):
            print(f'L{ln+end} OUT: {s if s else repr(v)[:300]}'[:1500]); 
            if trail: print('      DOC:','\n           '.join(trail))
        elif trail and '#' in srcl[end-1] and any(ch.isdigit() for ch in trail[0]): print(f'L{ln+end} STMT {srcl[end-1].strip()[:140]}')
    print(f'--- L{ln} {time.time()-t:.1f}s',flush=True)
