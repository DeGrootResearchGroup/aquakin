"""Shortfall and overflow of the 200 m3 holding volume by a hand level balance (no solver), cycle by cycle.
Fill: demand 400 m3 in 1 h, supply 50 m3 in it; other 5 h bring 250 m3. Start 100 m3. Ignores the 1 % pump cut-out."""
V=100.;sh=ov=0
for c in range(8):
    draw=min(400.,V+50.); sh+=400-draw; V=V+50-draw
    V+=250; o=max(0,V-200); ov+=o; V-=o
print('hand: shortfall',sh,'(plus up to 2 m3/cycle of cut-out = ',sh+16,') overflow',ov,'(+',16,') end level',V)
