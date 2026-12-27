from edge import *
src=open('e3.py').read(); exec(src[src.index('import pickle'):src.index('for n,g in dict(jit')]); go('pattern_in_jit',J8); go('jit_twice',lambda:(J1(),))
exec(src[src.index('def rel'):src.index('for n,e in dict(new_unit')]); go('edit new_controller',edited(add_ctl))

B=dict(pattern=chk)
def dc():
    p=two(); gr(p); q=copy.deepcopy(p); a=gr(q); m=q.units['a'].model; q.add_unit(tank('z',m)); q.connect('s.out','z'); gr(q); return a.sum(),gr(p).sum(),pat(p),pat(q)
go('deepcopy',dc)
def sbr(feed_='batch'):
    ph=[SBRPhase('fill',.05,feed=True,mixed=True),SBRPhase('react',.08,mixed=True,aerated=True),SBRPhase('settle',.04,settle=True),SBRPhase('decant',.05,decant=True),SBRPhase('waste',.01,waste=True),SBRPhase('idle',.02)]
    st=InterfaceSettling(v_settle=40.,area=200.)
    p=Plant('w',time_unit='d'); u=SBRUnit('q',A,ph,full_volume=1000.,feed_flow=8000.,decant_flow=7600.,waste_flow=2000.,settling=st,feed='storage',storage_volume=500.,initial_fraction=.5,conditions={'T':293.15},aeration=Aeration(kla=100.))
    p.add_unit(u); p.add_unit(tank('b',A,ports=('e','w'))); p.add_unit(RatioSplitter('s',A,{'out':.8,'back':.2})); p.add_unit(MixerUnit('mx',['f','r'],A)); p.connect('mx','q.feed'); p.connect('q.effluent','b.e'); p.connect('q.waste','b.w'); p.connect('b','s'); p.connect('s.back','mx.r'); p.add_influent('feed',feed(1200.),to='mx.f'); return p
def full(mk):
    p=mk(); print(TREE,'check',p.check().ok,'n',p.initial_state().size); r=sol(p); print(TREE,'pat',chk(p),pat(p)); return r
go('sbr solve',lambda:full(sbr)); go('sbr grad',lambda:gr(sbr()))
def mix():
    p=two(MixerUnit('u',['in','x'],A)) if False else None
    p=Plant('w',time_unit='d'); [p.add_unit(tank(n,A,aer=Aeration(kla=100.))) for n in 'ab']; p.add_unit(MixerUnit('m',['f','r'],A)); p.connect('m','a'); p.connect('a','b'); p.add_unit(RatioSplitter('s',A,{'out':.6,'back':.4})); p.connect('b','s'); p.connect('s.back','m.r'); p.add_influent('feed',feed(),to='m.f'); return p
go('mixer',lambda:full(mix))
