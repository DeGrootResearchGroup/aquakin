"""Finding A, own layouts, warnings shown. RIGHT for SALK: charge balance by hand of the digester's saved state at the pH adm1's own
charge balance gives (rapid: SALK = NO... = -(1000*(sum of charges)) - SNH/14*-1), pKa at 35 C from van't Hoff."""
from lib import *
import math
def hand(d,pH,T=308.15):
    f=(1/298.15-1/T)/(100*.083145); pc=6.35-math.log10(math.exp(7646*f)); pn=9.25-math.log10(math.exp(51965*f)); h=10**-pH
    fr=lambda pk:1/(1+h/10**-pk)
    neg=d['S_IC']*fr(pc)+d['S_ac']/64*fr(4.76)+d['S_pro']/112*fr(4.88)+d['S_bu']/160*fr(4.82)+d['S_va']/208*fr(4.86)
    nh4=d['S_IN']*(1-fr(pn)); return 1000*(neg-nh4)   # + SNH/14 below
def go(name,build):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); p=build(); chk=p.check(); ss=p.steady_state()
        try: u=[str(x)[:120] for x in p.check_units()]
        except Exception as e: u=repr(e)[:120]
    o=st(p,ss); out=show(name,o[('out','out')] )
    dig=[n for n in p.units if n.startswith('d')][-1]
    z=p.named_state(ss.state)[dig]; pH=float(p.units[dig].operating_pH(jnp.asarray(ss.state)[p._state_layout.slices[dig]] if hasattr(p,'_state_layout') and hasattr(p._state_layout,'slices') else p.units[dig]and _slice(p,ss,dig),p._params_for_unit(dig,p.default_parameters())))
    print(f"    conv {bool(ss.converged)}, check ok {chk.ok}, pH {pH:.3f}; RIGHT SALK by hand {hand(z,pH)+out['SNH']/14:.2f}; warnings {[str(x.message)[:110] for x in w]}; check_units {u}")
def _slice(p,ss,n):
    s=p.named_state(ss.state)[n]; return jnp.asarray([s[k] for k in b.species])
def base(nd,mix,series=False,store=False):
    def f():
        p=Plant('x',time_unit='d')
        if series:
            p.add_unit(ADM1DigesterUnit('d1',b,volume=1700.)); p.add_unit(ADM1DigesterUnit('d2',b,volume=1700.)); p.add_unit(MixerUnit('out',['in'],a))
            p.add_influent('f',a.influent(S,Q=178.5,T=288.15),to='d1',translator=ASM1toADM1(a,b)); p.connect('d1','d2'); p.connect('d2','out',translator=ADM1toASM1(b,a)); return p
        for i in range(nd): p.add_unit(ADM1DigesterUnit(f'd{i}',b,volume=3400./nd))
        ports=[f'i{i}' for i in range(nd)]
        for i in range(nd): p.add_influent(f'f{i}',a.influent(S,Q=178.5/nd,T=288.15),to=f'd{i}',translator=ASM1toADM1(a,b))
        if mix:
            p.add_unit(MixerUnit('join',ports,b)); p.add_unit(MixerUnit('out',['in'],a))
            for i in range(nd): p.connect(f'd{i}',f'join.{ports[i]}')
            p.connect('join','out',translator=ADM1toASM1(b,a))
        else:
            p.add_unit(MixerUnit('out',ports,a))
            for i in range(nd): p.connect(f'd{i}',f'out.{ports[i]}',translator=ADM1toASM1(b,a))
        return p
    return f
go('two in parallel, an interface each',base(2,False))
go('two in parallel, adm1 mixer, one interface',base(2,True))
go('two in series',base(1,False,series=True))
