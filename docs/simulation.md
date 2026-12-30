# Simulation

Once you have a model, run it in a **reactor** (one volume or one flow path) or
in a whole **plant** (a flowsheet of units joined by streams and recycles).

| If you want to… | Read |
|---|---|
| simulate a batch test, a plug-flow reactor, a biofilm or a particle track; dose or switch during a run; set the integrator, or get a failing solve through | [Reactors](reactors.md) |
| run the BSM1, BSM2 and A²O plants: steady state, initial states, dynamic runs, reading a plant solution, performance indices, cost and greenhouse gases; check a plant's units and mass balance | [Plant-wide simulation](plants.md) |
| solve one plant many times, in a sweep or a loop, without compiling it each time | [Many solves of one plant](many_plant_solves.md) |
| judge a plant of your own: its effluent against permit limits (means, maxima, percentiles, time over a value, loads), its energy, sludge, cost and carbon, from Python or as an `evaluate` study | [Judging a plant: effluent, energy and permit limits](plant_evaluation.md) |
| compare what-if runs of one plant: named scenarios or a sweep of one or two settings, each run evaluated and set side by side, and a change to the flowsheet itself compared as a second flowsheet | [Comparing scenarios: what-if studies](scenario_studies.md) |
| build a treatment plant of your own from the unit operations: ports and recycles, an activated-sludge line, units of different models, tanks, biofilm carriers, SBRs, clarifiers, disinfection, temperature | [Building a flowsheet](custom_flowsheets.md) |
| control a plant: a control law written as an expression, or a recycle pump a controller drives (BSM1's nitrate loop) | [Control loops](plant_control.md) |
| model a basin divided into anoxic and aerated zones, with an internal recycle, as one tank | [Activated-sludge tanks of several zones](zoned_tanks.md) |
| drive a plant with a measured record, a feed that follows a pattern, a pump schedule, or laboratory and SCADA records | [Influents](influents.md) |
| save a plant as a file, lay out a project folder, run reproducible studies from Python or the command line, or draw and edit it in the browser | [Flowsheet files, studies and the editor](plant_files.md) |
| calibrate a model on batch tests, compute their information, or design the next batch experiment, as a study of a batch reactor saved in a project | [Studies of a batch reactor](reactor_studies.md) |
| install the flowsheet editor on a computer without Python | [Installing the editor without Python](installing_the_editor.md) |
| work with an AI assistant (Claude or another MCP app) on models, flowsheets and studies, under your own account | [Using aquakin from an AI assistant](ai_assistants.md) |

```{toctree}
:maxdepth: 2

reactors
plants
many_plant_solves
plant_evaluation
scenario_studies
custom_flowsheets
plant_control
zoned_tanks
influents
plant_files
reactor_studies
installing_the_editor
ai_assistants
```
