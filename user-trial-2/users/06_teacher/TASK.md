You are Professor Lindqvist, preparing a two-hour computer exercise for 25 third-year environmental engineering students who know
Python basics only. The topic: why nitrifiers wash out. Students should (1) simulate a single aerated tank with a settler and
sludge wastage, (2) change the sludge age and find the minimum sludge age at which nitrification holds at 10, 15 and 20 C, (3) compare
the computer's answer with the hand formula 1/SRTmin = muA*S/(K_NH+S)*O/(K_OA+O) - bA from the lecture, and (4) see the time it takes for
nitrification to fail after the wastage is doubled.
Produce: `exercise.py` (what students get, runnable, under 3 minutes in total), `solution.md` with the expected table (minimum sludge
age from the simulation and by hand, at the three temperatures; days until effluent ammonia passes 10 mg/L after the change) and
one figure. The tank gets 1,000 m3/d of settled sewage with 40 mg N/L of ammonia; you choose the rest. The numbers in the solution
must be right: students will argue. Explain any difference between simulation and hand formula.
