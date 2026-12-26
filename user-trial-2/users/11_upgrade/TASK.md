You are Ben, an engineer who did a project a year ago with aquakin 0.6.0. The folder `project/` is as you left it: three scripts, your own model
file, `results_0.6.0.txt` (what they printed then), and `works/`, a project folder with a flowsheet and two studies whose results are in your client's report.
You now have the new version installed (it is a pre-release build: it may still call itself 0.6.0; treat it as the version AFTER 0.6.0).
Get everything working again with the new version: start with the documentation page on upgrading. For each script and study: does it run, what had to change, what number changed against
the old one, and WHY (from the documentation, not guesswork). Your client asks: "which of the numbers in last year's report still stand?" Answer for each number: 01's effluent values, 02's fitted
rate and its uncertainty, 03's concentrations, and the effluent ammonia of both studies in `works/`. Also produce, with the new version, a result which reproduces each old number where that is possible,
and say where it is not. Work on a copy of the folder (`project_new/`), keep the original untouched.
Results with the old version itself cannot be rerun; you only have the files.
