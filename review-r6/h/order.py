import re
exec(open('plan.py').read().split("print(sum")[0])
rows=[r for r in rows if not r[0]]
last=re.compile(r'colored_jac|discrete_adj|stable_adj|adjoint_traj|coupling_pattern|forward_fast|tracer_leak|compile_cache|cache_key|fast_tier|example_ozone|slow_|shared_|rule_ref|raises|layering|local_checks|pre_push|weekly|constraints|coverage|issue_track|memory')
top=['tests/integration/test_golden_numbers.py']
a=[r for r in rows if r[3] not in top and not last.search(r[3])]
a.sort(key=lambda r:r[1])
b=[r for r in rows if last.search(r[3])]
open('files.txt','w').write('\n'.join(top+[r[3] for r in a]+[r[3] for r in b])+'\n')
