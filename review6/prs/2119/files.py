import os,stat,shutil,tempfile,warnings,sys,aquakin,yaml
from pathlib import Path
from aquakin.study import *
import aquakin.study as st
from aquakin.utils.result_files import write_text_atomic,write_yaml
warnings.simplefilter('ignore'); print(aquakin.__file__)
def t(n,f):
    try: r=f(); print(f'{n:46}','->',str(r)[:260],flush=True)
    except BaseException as e: print(f'{n:46}','-> ERR',type(e).__name__,str(e).replace('\n',' ')[:330],flush=True)
mode=lambda p:oct(stat.S_IMODE(os.stat(p).st_mode))
D=Path(tempfile.mkdtemp()); os.chmod(D,0o755)
for um in (0o022,0o002,0o077):
    os.umask(um); p=D/f'n{um}'; write_text_atomic(p,'x'); print('umask',oct(um),'new',mode(p))
os.umask(0o022)
for md in (0o640,0o664,0o444,0o600,0o755,0o2664):
    p=D/f'e{md:o}'; p.write_text('a'); os.chmod(p,md); t(f'replace {md:o}',lambda:(write_text_atomic(p,'b'),mode(p),p.read_text())[1:])
(D/'real').write_text('a'); (D/'ln').symlink_to('real'); t('symlinked file',lambda:(write_text_atomic(D/'ln','b'),(D/'ln').is_symlink(),(D/'real').read_text())[1:])
(D/'dangling').symlink_to('nowhere'); t('dangling symlink',lambda:(write_text_atomic(D/'dangling','b'),(D/'dangling').read_text())[1:])
t('240-char name',lambda:write_text_atomic(D/('n'*215+'.yaml'),'b').name[:5]); print('left over',[x.name[:40] for x in D.iterdir() if x.name.endswith('.tmp')])
# project from 0.6.0
src=Path('../2116/g06b/asm1'); P=D/'proj'; shutil.copytree(src,P); L=D/'link'; L.symlink_to(P)
st.unfreeze_study(P/'studies/cal',discard_results=True); st.unfreeze_study(P/'studies/dyn',discard_results=True); 
for x in ('prof','post','eval','rank','scen'): shutil.rmtree(P/'studies'/x)
def frz(tag,cwd,path):
    old=os.getcwd()
    try:
        os.chdir(cwd); c=st.copy_study(path,tag); q=Path(path).parent/tag; r=st.freeze_study(q); s=yaml.safe_load((q/'snapshot/flowsheet.yaml').read_text()); from aquakin.plant import Plant
        m=[v['source'] for v in s['models'].values()]; Plant.from_spec(q/'snapshot/flowsheet.yaml'); u=st.rename_study(q,tag+'R'); k=st.check_study(Path(path).parent/(tag+'R')); return c,u,m,k.state
    finally: os.chdir(old)
for tag,cwd,path in (('a1',D,P/'studies/dyn'),('a2',D,Path('proj/studies/dyn')),('a3',P,Path('studies/dyn')),('a4',P/'studies/dyn',Path('.')),('a5',P/'studies',Path('dyn')),('a6',D,Path('link/studies/dyn')),('a7',L/'studies',Path('../studies/dyn')),('a8','/',P/'studies/cal')): t(f'copy+freeze+rename {tag} {path}',lambda:frz(tag,cwd,path))
t('freeze . from inside',lambda:(os.chdir(P/'studies/a1R'),st.unfreeze_study('.',discard_results=True),st.freeze_study('.')['from'],os.chdir('/'))[2])
print('modes',mode(P/'studies/a2R/study.yaml'),mode(P/'studies/a2R/frozen.yaml'),mode(P/'studies/a2R/snapshot/flowsheet.yaml'),mode(P/'studies/a2R/snapshot'))
# encodings
E=P/'studies/enc'; E.mkdir(); base=(P/'studies/dyn/study.yaml').read_text().replace('study:\n','study:\n  description: "Débit élevé à 20 °C"\n',1)
for enc,nl in (('utf-8','\n'),('utf-8-sig','\n'),('utf-8','\r\n'),('latin-1','\n'),('cp1252','\r\n'),('utf-16','\n'),('utf-8','\r')):
    (E/'study.yaml').write_bytes(base.replace('\n',nl).encode(enc)); t(f'study {enc} {nl!r}',lambda:st.load_study(E).description); 
    if enc in('latin-1','utf-16'): t('   list_studies',lambda:[(s['name'],s['state'],str(s.get('reasons') or s.get('error'))[:150]) for s in st.list_studies(P) if s['name']=='enc']); t('   rename other',lambda:st.rename_study(P/'studies/a3R','a3R2')); t('   rename back',lambda:st.rename_study(P/'studies/a3R2','a3R'))
fs=(P/'flowsheet.yaml').read_text().replace('name: asm1\n','name: "Débit"\n',1)
shutil.rmtree(E)
from aquakin.plant import Plant
for enc in ('utf-8','utf-8-sig','latin-1','utf-16'):
    q=D/f'f_{enc}.yaml'; q.write_bytes(fs.encode(enc)); t(f'flowsheet {enc}',lambda:Plant.from_spec(q).name)
    q=D/f'm_{enc}.yaml'; q.write_bytes('# modèle\nextends: asm1\nmodel: {name: mm, description: "é"}\n'.encode(enc)); t(f'model {enc}',lambda:aquakin.load_model_from_file(q).name)
    q=D/f'n_{enc}.yaml'; q.write_bytes(f'extends: m_{enc}.yaml\nmodel: {{name: mn}}\n'.encode()); t(f'model extending {enc}',lambda:aquakin.load_model_from_file(q).name)
