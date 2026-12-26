from f2_natural import *
for a in ("was_digester",):
    p,(u,sp)=globals()[a](); y=p.initial_state(); P=p.default_parameters()
    b=p._colored.adjoint_jacobian_builder(0.,1e-6,1e-6,y0=y); rf=p._colored._adjoint_builder[4]; pat=np.asarray(rf.pattern)
    L=p._state_layout
    for A in L:
        print(A, L[A], {B:int(pat[L[A][0]:sum(L[A]),L[B][0]:sum(L[B])].sum()) for B in L})
