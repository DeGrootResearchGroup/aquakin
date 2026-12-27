"""False alarm by a cancellation inside one entry: a unit adds k(.1+.6-.7)Z to M's rate as three terms (truth 0). The pattern HAS the entry (M,Z); every entry is in it. Also with Z small (1e-8), and next to a real term."""
from drop import *
for k in(1.,1e3,1e6,1e9):
    for z0 in(1.,1e-8):
        for real in(0.,1e-3):
            go(f'three terms cancel, k={k:g} Z={z0:g} real {real:g}',lambda:mk(lambda t,s,d:d.at[M].add(k*.1*s[Sx]+k*.6*s[Sx]-k*.7*s[Sx]+real*s[Sx])),y=lambda y:y.at[Sx].set(z0),T=2.)
