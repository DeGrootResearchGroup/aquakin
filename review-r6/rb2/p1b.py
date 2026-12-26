import re
s=open("p1.py").read(); a=s.index('print("analytic scan'); b=s.index('m=aquakin.load_model_from'); exec(s[:a]+s[b:])
