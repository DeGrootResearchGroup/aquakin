import subprocess,sys,re
P="aquakin/core/precipitation_equilibrium.py"; C="aquakin/plant/cstr.py"
tp="tests/unit/test_precipitation_equilibrium_solver.py"; tc="tests/unit/test_cstr.py"; ts="tests/unit/test_aeration_stripping.py"; tg="tests/integration/test_aeration_declared_gases.py"; tm="tests/integration/test_precipitation_mass_units.py"
M=[("mass any",P,"closed = jnp.all(","closed = jnp.any(",tp),("mass first ion pair only",P,"jnp.abs(mass) <= _MASS_TOL * totals)","(jnp.abs(mass) <= _MASS_TOL * totals)[:2])",tp),
("super any",P,"unsaturated = jnp.all(","unsaturated = jnp.any(",tp),("super last only",P,"(si <= _SI_TOL) | excluded)","((si <= _SI_TOL) | excluded)[-1:])",tp),
("solub any",P,"on_solubility = jnp.all(","on_solubility = jnp.any(",tp),("negative any",P,"jnp.all(-_X_TOL * scale <= X)","jnp.any(-_X_TOL * scale <= X)",tp),("negative gone",P," & jnp.all(-_X_TOL * scale <= X)","",tp),
("last inlet only",C,"mass_total = mass_total + s.Q * s.C","mass_total = s.Q * s.C",tc),("last flow only",C,"Q_total = Q_total + s.Q\n            mass","Q_total = s.Q\n            mass",tc),
("gas no pressure",C,"pressure = ATMOSPHERE_PA * float(aeration.pressure_factor)","pressure = ATMOSPHERE_PA",tg),("O2 no pressure",C,"float(aeration.do_sat) * float(aeration.beta) * float(aeration.pressure_factor)","float(aeration.do_sat) * float(aeration.beta)",tg),
("mask lost",C,"av.sat_vec * (1.0 - o2) + o2 * sat_o2","av.sat_vec * o2 + sat_o2",ts),("gas sat dropped",C,"av.sat_vec * (1.0 - o2) + o2 * sat_o2","o2 * sat_o2",ts),("sat scaled not set",C,"sat_o2 = do_sat * beta * float(pressure_factor)","sat_o2 = do_sat * beta",ts),
("Xeq unit",P,"Xeq = Xeq / solid_to_ref  # state units","Xeq = Xeq",tm),("Xeq unit inverse",P,"Xeq = Xeq / solid_to_ref  # state units","Xeq = Xeq * solid_to_ref",tm)]
for n,f,a,b,t in M:
  s=open(f).read(); k=s.count(a)
  if k<1: print(n,"NOT FOUND"); continue
  open(f,"w").write(s.replace(a,b,1))
  try: o=subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider","--no-header","-rf",t],capture_output=True,text=True,timeout=300).stdout
  finally: open(f,"w").write(s)
  fl=re.findall(r"FAILED \S+::(\S+)",o); print(f"{n:26s} {o.strip().splitlines()[-1][:70]} | {[x[:75] for x in fl][:6]}",flush=True)
