== w1
states 0
[18s] grad 1 | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[7s] grad 2 | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[6s] grad 3 (no block) | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[6s] value_and_grad | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[16s] jacrev 4 outputs | relerr 0.0e+00 warnings (returned,ready,barrier) (4, 4, 4) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.B. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[15s] jit call 1 | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[0s] jit call 2 | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[0s] jit call 3 | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
== w2
['simple_decay.A_to_B.k', 't0.T', 't1.T', 't2.T', 'late.output_flow']
[29s] vmap 1 | relerr 0.0e+00 warnings (returned,ready,barrier) (3, 3, 3) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[0s] vmap 2 | relerr 0.0e+00 warnings (returned,ready,barrier) (3, 3, 3) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[16s] lax.map | relerr 0.0e+00 warnings (returned,ready,barrier) (3, 3, 3) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[7s] scan | relerr 0.0e+00 warnings (returned,ready,barrier) (3, 3, 3) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[1s] pmap | RAISED ValueError pytree does not match out_structure
[21s] two solves in one loss | relerr 0.0e+00 warnings (returned,ready,barrier) (2, 2, 2) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ', 'effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[7s] remat | RAISED UnexpectedTracerError Encountered an unexpected tracer. A function transformed by JAX had a side effect, allowing for a reference to an intermediate value with type float64[2] wrapped in a DynamicJaxprTracer to escape the 
jax.debug.callback failed
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 108, in debug_callback_impl
    callback(*args)
    ~~~~~~~~^^^^^^^
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 504, in _flat_callback
    callback(*args_, **kwargs_)
    ~~~~~~~~^^^^^^^^^^^^^^^^^^^
  File "/tmp/claude-0/s/258095737608/scratchpad/pr/cb2/aquakin/integrate/pattern_miss.py", line 130, in warn
    warnings.warn(_message(name(int(where))), RuntimeWarning, 2)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colored_jacobian=False). This is a fault in aquakin: please report it with the flowsheet.
jax.debug.callback failed
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 108, in debug_callback_impl
    callback(*args)
    ~~~~~~~~^^^^^^^
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 504, in _flat_callback
    callback(*args_, **kwargs_)
    ~~~~~~~~^^^^^^^^^^^^^^^^^^^
  File "/tmp/claude-0/s/258095737608/scratchpad/pr/cb2/aquakin/integrate/pattern_miss.py", line 130, in warn
    warnings.warn(_message(name(int(where))), RuntimeWarning, 2)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colored_jacobian=False). This is a fault in aquakin: please report it with the flowsheet.
[15s] filter error | (['JaxRuntimeError: \'INTERNAL: CpuCallback error calling callback: Traceback (most recent call last):\\n  File "/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2108/b/w2.py", line 26, \' ... \'nt but is slower. To check it, take the gradient with IntegratorConfig(colored_jacobian=False). This is a fault in aquakin: please report it with the flowsheet.\'', 'JaxRuntimeError: \'INTERNAL: CpuCallback error calling callback: Traceback (most recent call last):\\n  File "/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2108/b/w2.py", line 26, \' ... \'nt but is slower. To check it, take the gradient with IntegratorConfig(colored_jacobian=False). This is a fault in aquakin: please report it with the flowsheet.\''], 0)
[14s] filter ignore | (['relerr 0.0e+00', 'relerr 0.0e+00'], 0)
[14s] filter default | (['relerr 0.0e+00', 'relerr 0.0e+00'], 2)
[13s] filter once | (['relerr 0.0e+00', 'relerr 0.0e+00'], 2)
[8s] after error, again | relerr 0.0e+00 warnings (returned,ready,barrier) (1, 1, 1) ['effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. ']
[6s] 3 threads | (3, 3, [0.0, 0.0, 0.0])
jacrev all states, 2 times (18, 5) warnings (4, 4, 4) distinct 2
[15s] jacrev over the whole trajectory | None
== w3
['simple_decay.A_to_B.k']
[19s] adjoint_trajectory | relerr 0.0e+00 warnings (2, 2, 2) distinct 2 ['effect of t2.A. The backward steps it affects were done agai', 'effect of t2.B. The backward steps it affects were done agai']
[20s] dynamic_sensitivity reverse | relerr 0.0e+00 warnings (1, 1, 1) distinct 1 ['effect of t2.A. The backward steps it affects were done agai']
[0s] dynamic_sensitivity forward | RAISED TypeError forward-mode dynamic sensitivity runs the solve through solve_sensitivity, which does not accept ['integrator']; it accepts rtol / atol / sens_rtol / sens_error_control / factormax / dtmax / max_steps / corrector.
[17s] calibrate calibrate default | relerr 0.0e+00 warnings (11, 11, 11) distinct 2 ['effect of t2.A. The backward steps it affects were done agai', 'effect of t2.A. The backward steps it affects were done agai']
[40s] calibrate gauss_newton | relerr 0.0e+00 warnings (14, 14, 14) distinct 2 ['effect of t2.A. The backward steps it affects were done agai', 'effect of t2.B. The backward steps it affects were done agai']
[19s] calibrate laplace nll | relerr 0.0e+00 warnings (13, 13, 13) distinct 2 ['effect of t2.A. The backward steps it affects were done agai', 'effect of t2.A. The backward steps it affects were done agai']
[13s] calibrate multistart | relerr 0.0e+00 warnings (29, 29, 29) distinct 2 ['effect of t2.A. The backward steps it affects were done agai', 'effect of t2.A. The backward steps it affects were done agai']
[20s] sample_posterior | relerr 0.0e+00 warnings (13, 13, 13) distinct 2 ['effect of t2.A. The backward steps it affects were done agai', 'effect of t2.A. The backward steps it affects were done agai']
['dynamic_sensitivity', 'solve_sensitivity', 'steady_state_sensitivity']
(method: 'str' = 'lbfgsb', n_starts: 'int' = 1, starts: 'tuple | list | None' = None, jitter: 'float' = 0.5, jitter_schedule: 'tuple | None' = None, seed: 'int' = 0, max_iter: 'int' = 500, tol: 'float' = 1e-06, param_halfwidth: 'float | None' = None, bounds: 'dict | None' = None, use_model_bounds: 'bool' = True) -> None
(n_chains: 'int' = 4, n_draws: 'int' = 1000, n_warmup: 'int' = 500, seed: 'int' = 0) -> None
== some
vmap, members 1 and 3 miss: 0.0 warnings (2, 2, 2) [' lacks an effect of t2.A. The backward steps it affects were done agai', ' lacks an effect of t2.A. The backward steps it affects were done agai']
[  0.         -28.47816666   0.         -56.95633333]
optimize_design (array([100.]), array([100.])) (12, 12, 12)
nan params The stable discrete-adjoint solve (its budget is the smaller of IntegratorConfig.max_steps and DifferentiationConfig.adjoint_max_steps) hit its integrator step budget (max_steps=100000) before complet (0, 0, 0)
== calm
right pattern, BSM1 order 3: warnings (0, 0, 0) [] finite True
== react
batch order 3 low False  4234487f841872dc 55202.008110730516
batch order 3 low True  4234487f841872dc 55202.008110730516
batch order 5 low False  b5680ca625931d78 55201.9984421079
batch order 5 low True  b5680ca625931d78 55201.9984421079
(rtol: 'float' = 1e-06, atol: 'object' = None, integrator: 'IntegratorConfig' = IntegratorConfig(order=3, factormax=3.0, colored_jacobian='auto', dtmax=None, max_steps=100000, solver=None, rtol=None, atol=None, persistent_newton=False), diff: 'DifferentiationConfig' = DifferentiationConfig(mode='reverse', method='stable', check_finite=True, adjoint_max_steps=100000, adjoint_low_memory=False)) -> None (mode: 'str' = 'reverse', method: 'str' = 'stable', check_finite: 'bool' = True, adjoint_max_steps: 'int' = 100000, adjoint_low_memory: 'bool' = False) -> None
(rhs: 'Callable', y0: 'jnp.ndarray', params: 'jnp.ndarray', t_span: 'tuple[float, float]', t_eval: 'jnp.ndarray | None' = None, *, rtol: 'float' = 1e-06, atol: 'float | jnp.ndarray' = 1e-09, dt0: 'float' = 1e-06, max_steps: 'int' = 200000, time_dependent: 'bool' = False, primal_rhs: 'Callable | None' = None) -> 'jnp.ndarray'
implicit_euler_adjoint_solve ['0x1.edd26ba759127p-1', '0x1.0c339e247054dp-6']
esdirk_adjoint_solve ['0x1.ee084c31fb179p-1', '0x1.0c23008bd74e0p-6']
== exit unused
/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py:504: RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take
  callback(*args_, **kwargs_)
end of script
== exit used
/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py:504: RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take
  callback(*args_, **kwargs_)
-28.478166664784467
end of script
== exit error
jax.debug.callback failed
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 108, in debug_callback_impl
    callback(*args)
    ~~~~~~~~^^^^^^^
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 504, in _flat_callback
    callback(*args_, **kwargs_)
    ~~~~~~~~^^^^^^^^^^^^^^^^^^^
  File "/tmp/claude-0/s/258095737608/scratchpad/pr/cb2/aquakin/integrate/pattern_miss.py", line 130, in warn
    warnings.warn(_message(name(int(where))), RuntimeWarning, 2)
    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colored_jacobian=False). This i
Traceback (most recent call last):
  File "/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2108/b/exit.py", line 4, in <module>
    if m=="error": warnings.simplefilter("error"); print(np.asarray(g(q))[:2])
                                                                    ~^^^
jax.errors.JaxRuntimeError: INTERNAL: CpuCallback error calling callback: Traceback (most recent call last):
  File "/usr/local/lib/python3.13/site-packages/jax/_src/callback.py", line 815, in _wrapped_callback
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 197, in _callback
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 111, in debug_callback_impl
  File "/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py", line 504, in _flat_callback
  File "/tmp/claude-0/s/258095737608/scratchpad/pr/cb2/aquakin/integrate/pattern_miss.py", line 130, in warn
RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colored_jacobian=False). This i
--------------------
For simplicity, JAX has removed its internal frames from the traceback of the following exception. Set JAX_TRACEBACK_FILTERING=off to include these.
== exit plain2
/usr/local/lib/python3.13/site-packages/jax/_src/debugging.py:504: RuntimeWarning: The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take
  callback(*args_, **kwargs_)
end of script
== study
late.out [ 1.          1.          1.          1.          1.          1.
  1.          1.         37.87199946]
== cal 0 broken | log mentions 1 0 | fresh
 
  run.yaml warnings [('RuntimeWarning', ' lacks an effect of t2.A. The backward steps it affects were done again with the', None)]
  study_results warnings [{'class': 'RuntimeWarning', 'message': "The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colore
== fis 0 broken | log mentions 1 0 | fresh
 
  run.yaml warnings [('RuntimeWarning', ' lacks an effect of t2.A. The backward steps it affects were done again with the', None)]
  study_results warnings [{'class': 'RuntimeWarning', 'message': "The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colore
== post 0 broken | log mentions 1 0 | fresh
 
  run.yaml warnings [('RuntimeWarning', ' lacks an effect of t2.A. The backward steps it affects were done again with the', None)]
  study_results warnings [{'class': 'RuntimeWarning', 'message': "The sparsity pattern of the reverse-mode gradient's Jacobian lacks an effect of t2.A. The backward steps it affects were done again with the dense Jacobian, which corrects the gradient but is slower. To check it, take the gradient with IntegratorConfig(colore
editor results mention 1
list_studies mention 3
--json 1 {"event": "cancelled"}
 PATTERN BROKEN

== second
cb2 states 55
RIGHT (central difference of the gradient) 1989.7774477387031 1989.7927089582054 (second difference of the solve) 1989.8843677247492
[361s] GOT jax.grad(jax.grad) default | 1989.7302627085191
