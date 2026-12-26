import warnings,glob,json,sys,re; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__)
root='/tmp/claude-0/s/258095737608/scratchpad/pr/2126'; out={}
from aquakin import load_model,load_model_from_file
for f in sorted(glob.glob(root+'/aquakin/models/*.yaml')):
    n=f.split('/')[-1][:-5]
    try: out[n]=load_model(n).time_unit
    except Exception as e: out[n]=type(e).__name__
for f in sorted(glob.glob(root+'/tests/**/*.yaml',recursive=True)+glob.glob(root+'/examples/**/*.yaml',recursive=True)+glob.glob(root+'/aquakin/projects/**/*.yaml',recursive=True)):
    if 'species:' not in open(f).read() : continue
    try: out[f[len(root):]]=load_model_from_file(f).time_unit
    except Exception as e: out[f[len(root):]]='ERR '+type(e).__name__
# parameter sets
for f in sorted(glob.glob(root+'/aquakin/models/parameter_sets/**/*.yaml',recursive=True)):
    s=f.split('/')[-1][:-5]
    for n in list(out):
        if '/' in n: continue
        try: out[f'{n}+{s}']=load_model(n,parameter_set=s).time_unit
        except Exception: pass
# yaml blocks of the docs
import yaml,tempfile,os
i=0
for d in sorted(glob.glob(root+'/docs/*.md')+[root+'/README.md']):
    for b in re.findall(r"```yaml\n(.*?)```",open(d).read(),re.S):
        if 'reactions:' in b and 'species:' in b:
            i+=1; p=os.path.join(tempfile.mkdtemp(),'m.yaml'); open(p,'w').write(b)
            try: out[f'{os.path.basename(d)}#{i}']=load_model_from_file(p).time_unit
            except Exception as e: out[f'{os.path.basename(d)}#{i}']='ERR '+type(e).__name__
json.dump(out,open(sys.argv[1],'w'),indent=1); print(len(out))
