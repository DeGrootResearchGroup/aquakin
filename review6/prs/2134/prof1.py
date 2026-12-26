import cProfile,pstats,sys; sys.argv=["pert.py","3","w1","100"]
import jax; jax.config.update("jax_log_compiles",False)
cProfile.run(open("pert.py").read(),"p.out"); pstats.Stats("p.out").sort_stats("cumtime").print_stats(45)
