. ../env.sh
for c in w1 w0 w2 w3 z1; do on 2139 pert.py 25 $c 170 > f_$c.txt 2>&1; done
for isa in AVX2 SSE4_2; do XLA_FLAGS=--xla_cpu_max_isa=$isa JAX_COMPILATION_CACHE_DIR=$S/r6/prs/2134/cache_$isa on 2139 pert.py 25 w1 170 > f_w1_$isa.txt 2>&1; done
