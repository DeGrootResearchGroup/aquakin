"""Disinfection numbers. A stream bypassing the UV unit and rejoining: the mixed effluent's indicator density.
RIGHT: flow-weighted balance of organisms, (Qb*N0+Qt*N0*10^-log)/(Qb+Qt), by hand; and UV log = intensity*V/Q*86400/d10."""
from gp import *
print(aquakin.__file__)
def pl(dens_first=False):
    p=aquakin.Plant('uv',time_unit='d')
    p.add_unit(RatioSplitter('sp',m,{'treat':.9,'bypass':.1})); p.add_unit(UVUnit('uv',m,volume=.05,intensity=10.,d10=10.,inlet_density=1e6)); p.add_unit(MixerUnit('mx',['a','b'],m))
    p.add_unit(ChlorineContactUnit('cl',m,volume=30.,dose=3.,ct_per_log=4/1440.,decay_rate=5.,inlet_density=1e6)); 
    p.add_influent('feed',m.influent({'A':5.},Q=1000.),to='sp.in'); p.connect('sp.treat','uv.in'); p.connect('uv.out','mx.a'); p.connect('sp.bypass','mx.b'); p.connect('mx.out','cl.in'); return p
p=pl(); print(p.check()); s=p.solve((0.,2.),jnp.linspace(0,2,5)); L=10*.05/900*86400/10
print('uv.out GOT',float(p.stream(s,'uv.out').org[-1]),'RIGHT',1e6*10**-L)
N=(100*1e6+900*1e6*10**-L)/1000; print('mixed with the 10 % bypass GOT',float(p.stream(s,'mx.out').org[-1]),'RIGHT',N)
res=3*(1000/30)/(1000/30+5); l2=res*.5*30/1000/(4/1440.); print('after chlorine GOT',float(p.stream(s,'cl.out').org[-1]),'RIGHT',N*10**-l2)
