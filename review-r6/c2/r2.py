from h import *
import re
d=W/'res'; e=ed(d/'flowsheet.yaml'); e.refresh_studies()
txt=lambda c: re.sub(r'\s+',' ',re.sub('<[^>]*>',' ',str(c['svg'])))[:330]
for n in sys_argv if 'sys_argv' in globals() else ['fisher','rank','cal','prof','post','ev','evh','sc','sim','simh']:
    try: e.show_results(n)
    except Exception as x: print(n,'ERR',x); traceback.print_exc(limit=4); continue
    s=e.state; print('########',n,s.results_mode,s.message if s.message_colour=='error' else '',s.results_note,s.results_warned_heading,s.results_unrecorded)
    if s.results_mode=='analysis':
        for l in s.results_lines: print('  L',l)
        for t in s.results_tables:
            print('  T',t['title'],t['columns']); [print('    ',r) for r in t['rows'][:14]]
        print('  charts',[(c['channel'],txt(c)) for c in s.results_view_charts][:4])
    if s.results_stream_choices: print('  streams',s.results_stream_choices,s.results_channel_choices,s.results_channels,[(c['channel'],txt(c)) for c in s.results_charts][:5])
    raw=e._results; print('  RAW',json.dumps({k:raw[k] for k in ('summary','table','criterion','units') if k in raw})[:1500])
