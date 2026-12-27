"""Both shipped interfaces: traced pattern covers a sampled dense Jacobian over wide states, pH 4..9 and parameters x/÷ 3; compared with main's probed one."""
import warnings; warnings.simplefilter('ignore')
import aquakin,jax,jax.numpy as jnp,numpy as np,os,inspect
from aquakin.plant.translators import translator_coupling_pattern
from aquakin.plant import ASM1toADM1,ADM1toASM1
A=aquakin.load_model('asm1');D=aquakin.load_model('adm1'); rng=np.random.default_rng(5)
for nm,t in (('ASM1toADM1',ASM1toADM1(A,D)),('strict',ASM1toADM1(A,D,strict=True)),('ADM1toASM1',ADM1toASM1(D,A))):
    try: P=np.asarray(translator_coupling_pattern(t))
    except Exception as e: print(os.environ['TREE'],nm,type(e).__name__,str(e)[:100]); continue
    if nm=='strict': print(os.environ['TREE'],nm,P.sum()); continue
    s,g=t.source_model,t.target_model; b=np.maximum(np.abs(np.asarray(s.default_concentrations())),1e-3); ps,pt=np.asarray(s.default_parameters()),np.asarray(g.default_parameters())
    f=jax.jit(jax.vmap(jax.jacfwd(lambda c,pH,a,q:t.translate_with_parameters(c,a,q,digester_pH=pH))))
    n=3000; J=np.asarray(f(jnp.asarray(b*10.**rng.uniform(-3,3,(n,b.size))),jnp.asarray(rng.uniform(4,9,n)),jnp.asarray(ps*3.**rng.uniform(-1,1,(n,ps.size))),jnp.asarray(pt*3.**rng.uniform(-1,1,(n,pt.size)))))
    T=(J!=0).any(0); print(os.environ['TREE'],nm,'pattern',P.sum(),'sampled',T.sum(),'missed',(T&~P).sum(),flush=True)
