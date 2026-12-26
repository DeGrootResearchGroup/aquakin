import re
s=open("complex.py").read(); s=s.replace('"750*1.5*(1+0.3*sin(2*pi*t/24))"','"18000*1.5*(1+0.3*sin(2*pi*t))"')
i=s.index("edits={"); j=s.index("for k,(f,kw)"); s=s[:j]+"edits={'influent Q':edits['influent Q']}\n"+s[j:]
exec(s)
