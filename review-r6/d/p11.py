"""Run the doc page's own blocks, then print the quantities its prose states."""
import sys,re,os,warnings
warnings.simplefilter('ignore')
sys.argv=['x','x']; src=open('runpage.py').read().split("page=sys.argv")[0]; exec(src)
def run(page):
    ns={}
    for lang,code,skip,ln in blocks(open('/home/user/aquakin/docs/%s.md'%page).read()):
        if lang=='yaml':
            m=re.match(r'#\s*(\S+\.ya?ml)',code)
            if m: open(m.group(1),'w').write(code)
        elif not skip:
            with contextlib.redirect_stdout(io.StringIO()): exec(code,ns)
    return ns
ns=run('fit_uncertainty'); r=aquakin.identifiability(ns['joint'])
print('names',r.names); print('corr',r.correlation); print('unid',[(d.relative_eigenvalue,d.loadings) for d in r.unidentifiable])
print('band',ns['result'].predictive_band(ns['reactor'],ns['C0'],ns['t_obs'],n_draw=5).median.shape,'draws',ns['draws'].shape,'samples',ns['samples'].draws.shape, 'prof ci',ns['prof'].ci,ns['prof'].delta)
ns=run('calibration'); s=ns['split']; print('split',s.ic_fractions,s.ic_fractions_std,s.joint_names)
ns=run('experiment_design'); c=ns['choice']; print('eff',c.efficiency,c.selected,ns['draws'].shape,ns['fim'].names, ns['discriminating'].experiments[0].t_obs)
