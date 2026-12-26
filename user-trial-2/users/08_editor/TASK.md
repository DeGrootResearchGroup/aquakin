You are Sofia, a plant superintendent. You do not program. A colleague installed the package's flowsheet editor on your computer; you use ONLY the
editor in the browser, plus the documentation pages. (You may use a command line only to start `aquakin-ui`, and to drive the browser as
described below. Do not write aquakin Python, do not hand-edit project files.)
Job: draw your plant from nothing (not from a template): influent 5,000 m3/d (COD 400, TKN 38, ammonia 26, alkalinity 250 mg/L as CaCO3, 14 C),
an anoxic tank of 600 m3, an aerobic tank of 1,800 m3 (DO held near 2 mg/L), internal recycle 15,000 m3/d, a secondary clarifier, return sludge
5,000 m3/d, waste sludge about 110 m3/d. Run it to steady state. Read the effluent ammonia, nitrate, TN and TSS, and the MLSS in the aerobic
tank. Then compare: waste 80, 110 and 160 m3/d, and the winter case at 9 C. Check against a permit of ammonia 3 mg/L and TN 15 mg/L. Save the project, close, reopen, and check the result
is still there. Then export or save a table or picture you could send to your manager.
How to drive the browser: Node with Playwright is installed (`node -e "require('playwright')"` works from any folder, chromium.launch() needs no options).
Start the editor in its browser/server mode on a free port in the background with your folder as the working directory, and write small Node scripts
which act as mouse and keyboard, taking screenshots you look at with the Read tool. Keep the browser open between scripts by launching chromium once with
`--remote-debugging-port=9333` and `chromium.connectOverCDP`. Act through what is visible on screen, as Sofia would. Stop your server and browser at the end.
"Runnable final.py" does not apply to you: the saved project folder and screenshots are the evidence. You may use up to 120 tool calls.
