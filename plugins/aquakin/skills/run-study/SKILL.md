---
name: run-study
description: Set up, run and read an aquakin study (a saved simulation, Fisher information, calibration, profile likelihood, sensor ranking, posterior sample, evaluation against limits, set of scenarios or sweep, or experiment design of a flowsheet or a batch reactor). Use when the user asks to simulate a plant, fit parameters, check identifiability, quantify a fit's uncertainty, rank sensors, judge a plant against permit limits, compare scenarios or sweep a parameter, plan a batch experiment, or rerun or compare existing studies.
---

# Running an aquakin study

A study is a folder under `<project>/studies/<name>/` with its settings,
results and run record. Use the aquakin MCP tools for every step.

1. **See what exists.** `list_studies` on the project: each study's kind,
   state (fresh, stale and why, not run, failed) and whether it is running.
   Reuse or copy (`copy_study`) a study rather than making a near duplicate.
   `rename_study` renames one; `delete_study` moves one to the project's
   `trash/`, and only when the user asked (one with results needs
   `discard_results=true`).
2. **Know the settings.** `study_settings` lists every kind and its fields,
   with which are required; `study_choices` lists the streams, parameters
   (`"<model>.<parameter>"`) and measured channels a study of the flowsheet
   may name. For what the analyses mean, read the guide: `read_doc_page` on
   `plant_files` (studies), `calibration`, `plant_calibration`,
   `plant_evaluation`, `scenario_studies`, `experiment_design` or
   `analysis_concepts`.
3. **Create or edit** with `create_study` / `update_study`. They validate the
   settings exactly as a run reads them, so fix what they report. Before a
   study reads a user's CSV (`data:`, `influents:`), call `preview_table` with
   the flowsheet: it says what each column matches, in which unit, or why not.
4. **Run** with `run_study`; for a simulation in time, call `estimate_results`
   first and tell the user when it warns (it says what to save less of). It
   returns once the run has started; it goes on in its own process. Poll `study_status` (its `running.progress`) until
   `running` is null, then read `state` and `reasons`.
   - A study with results is not run again unless `replace=true`; only pass
     it when the user asked, and offer `copy_study` to keep the old results.
   - A study runs once at a time; `cancel_study` stops a run.
5. **Read** with `study_results`: summaries, steady values and the results
   `index`. For a series, use `query_results` with the columns and time window
   the question needs, or `stats=true` (with a stream's flow-weighted means
   and loads), rather than the whole table; a stream
   the run did not save is the table `stream:<name>`, rebuilt from the saved
   states. Report
   the numbers the user asked for, with their units, and any notes (stale
   inputs, a newer aquakin).
   - Before trusting a simulation's numbers, `mass_balance` says whether the
     run conserves COD, N and P (it needs the run's unit states saved); when
     one does not close, its `*_by_unit` / `*_by_source` / `*_by_outlet`
     breakdowns say which unit or stream holds the difference.
   - To see a series rather than read it, or to show the user, call `chart`:
     a run in time's streams and channels (with `t` and a `limit`), or an
     analysis's own charts. To compare scenarios of one plant, make one
     `scenarios` study (named sets of parameter values, each optionally with
     its own influent tables, or a `sweep`): its
     `comparison` in `study_results` sets each run's figures and limit
     verdicts side by side, `chart` draws a stream across its runs or a
     sweep's figures, and `query_results` / `mass_balance` take `scenario` for
     one run. A change to the flowsheet itself is a study per flowsheet,
     compared with `compare`. The text gives each series' range, so read it.
   - For a fit's full uncertainty, add a `posterior` study naming the
     calibrate study (`fit:`), once that study is fresh. Before reporting its
     intervals, check every parameter's R-hat is below about 1.01 and its
     effective sample size is large enough; if not, run it with more draws.
   - To judge a plant against permit limits, add an `evaluate` study naming a
     simulate study (`simulation:`) run in time, once that study is fresh: its
     results give each limit's verdict, period means and worst period, and the
     energy, sludge, cost and carbon figures (`read_doc_page` on
     `plant_evaluation`).
   - A `design` study (a batch reactor only) writes its optimized experiments
     as an `experiments:` list; report them with the standard deviations at
     the start and at the optimum, and paste them into a `fisher` study to
     check another design against them.

Never unfreeze a study with results (`discard_results=true`) or replace
results without the user's explicit go-ahead: both delete their work.
