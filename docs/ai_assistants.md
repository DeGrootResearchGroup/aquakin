# Using aquakin from an AI assistant

`aquakin mcp` connects aquakin to an AI assistant, such as Claude Desktop,
Claude Code or any other app that supports the
[Model Context Protocol](https://modelcontextprotocol.io) (MCP). You then ask
the assistant in plain language ("which shipped model has two-step
nitrification?", "add a second aerobic tank to my plant", "calibrate the
nitrifier growth rate against these data"), and it answers by calling
aquakin's tools: it can read and check your project, write flowsheets, and
create, run and read [studies](plant_files.md).

The assistant runs under your own account and plan with its provider. aquakin
itself needs no account or key and sends nothing anywhere: the assistant's app
starts `aquakin mcp` on your computer, and every tool runs there. What a tool
returns, such as a model's parameters or your flowsheet, becomes part of your
conversation with the assistant, so it is sent to the assistant's provider like
anything else you type.

## Installing

**Claude Code.** Install the aquakin plugin, in a Claude Code session:

```text
/plugin install aquakin --marketplace DeGrootResearchGroup/aquakin
```

It starts the server for you and adds skills for the common tasks (building a
flowsheet, running a study, writing a model, analyzing in Python), which you
can also call as `/aquakin:build-flowsheet` and so on. The plugin runs the
aquakin release it was published with through
[uv](https://docs.astral.sh/uv/), which must be installed; the first start
downloads aquakin and its dependencies (a few hundred MB), once.

**Claude Desktop.** Download
[aquakin.mcpb](https://github.com/DeGrootResearchGroup/aquakin/releases/latest/download/aquakin.mcpb)
and open it, or drag it onto Claude Desktop's **Settings → Extensions**
window, then select **Install**. Claude Desktop installs aquakin and its
dependencies for the extension the first time it starts (a few hundred MB,
once). The extension's settings hold the switch that lets Claude run Python
scripts (see [below](#letting-the-assistant-run-python)).

**Any app, from your own installation.** Install aquakin with the `mcp` extra:

```bash
pip install "aquakin[mcp]"
```

Then tell your assistant's app how to start the server. The command is
`aquakin mcp`. If aquakin is installed in a virtual environment, give the full
path of the `aquakin` program in that environment (`which aquakin` on macOS or
Linux, `where aquakin` on Windows), because the app does not activate the
environment for you.

**Claude Code without the plugin.** Run this once, in a terminal:

```bash
claude mcp add aquakin -- aquakin mcp
```

**Claude Desktop without the extension.** Open **Settings → Developer → Edit Config**, add aquakin to
`mcpServers` in the file that opens, save it, and restart Claude Desktop:

```json
{
  "mcpServers": {
    "aquakin": {"command": "aquakin", "args": ["mcp"]}
  }
}
```

**Other apps.** Any MCP app takes the same command: `aquakin` with the
argument `mcp`, speaking over standard input and output.

## What the assistant can do

| Tool | What it does |
|---|---|
| `list_models`, `describe_model`, `read_model_file`, `check_model` | list the shipped kinetic models; show a model's species, reactions, stoichiometry and parameters; read a model's YAML source, the shipped ones or your own; check a model: whether it loads (each problem by field), whether its rates are dimensionally consistent, and whether each reaction conserves COD, N, P and what else its composition declares |
| `list_unit_kinds`, `describe_unit_kind`, `check_unit` | list the units a flowsheet can contain; show every setting of one kind; build one unit from settings and report its ports or why it cannot be built |
| `read_flowsheet`, `check_flowsheet`, `write_flowsheet` | read a flowsheet file; build the plant and report every problem in it, as the editor does, with the units its models and units declare checked against each other; write a flowsheet file, as the editor's Save does |
| `new_project` | start a project from a template, a benchmark plant (BSM1, or BSM2 with its sludge line) with a steady-state and a dry-weather study, copied into a folder without writing over anything there |
| `list_studies`, `study_settings`, `study_choices`, `read_study`, `create_study`, `update_study` | list a project's studies and where each stands; describe every kind of study and its settings, and the templates; list the streams, parameters and channels a study may name; read, create and edit a study |
| `characterize_influent` | turn laboratory measurements (total COD, TKN, ammonia, alkalinity, filtered COD, ...) into a model's influent states, with the fractions used, before a flowsheet influent's `lab:` is written (ASM1 models) |
| `preview_table` | preview a CSV table before a study reads it: its rows, time range and step, each column's range and missing values, and, given the flowsheet, what each column matches (a data table's `<stream>.<channel>`, or an influent's flow, temperature and species) and the unit it is converted into. The numbers are the file's, with the unit a column's header states |
| `estimate_results` | say how large a study's results will be before it runs, with a warning above 200 MB |
| `run_study`, `study_status`, `cancel_study`, `study_results`, `query_results` | start a run in the background, follow its progress, stop it, and read the results: the summaries and an index of the tables, then the columns, time window or statistics of a series the answer needs |
| `mass_balance` | check that a simulation conserves COD, N and P: what came in, went out, left as gas and accumulated, from its saved results |
| `chart`, `compare` | draw a study's results as pictures the assistant can see, with their numbers: channels of streams over a time window, with a permit limit drawn, or a calibration's fit, a profile, a posterior's histograms and how an evaluation's simulation met each permit limit, a stream across a scenarios study's runs or a sweep's figures against its parameter; compare one channel across several simulate studies on one chart |
| `copy_study`, `rename_study`, `delete_study`, `freeze_study`, `unfreeze_study` | copy or rename a study with its results, or delete it by moving it to the project's `trash/` folder; freeze it on a snapshot of its plant, or make it follow the flowsheet again |
| `project_settings`, `set_csv_style` | read a project's settings; set the CSV style its runs write tables in (commas and decimal points, or semicolons and decimal commas for a spreadsheet that expects them) |
| `list_doc_pages`, `search_docs`, `read_doc_page` | list, search and read this user guide, for the version of aquakin you have installed |
| `list_api`, `describe_api` | list the public functions and classes; give one's signature and full docstring |

The tools write the same files the editor and `aquakin study` write, and they
keep the same safeguards. A flowsheet file is not written over, a study's
results are not replaced, and a study with results is neither unfrozen nor
deleted, unless the assistant passes `replace` or `discard_results`. It is told to do
that only when you ask. Your assistant's app also shows which tools change
files, and may ask you before each such call.

A study runs in the background, so a long calibration does not hold up the
conversation: the assistant starts it, checks on it, and reads the results when
it has finished. Each run is a process of its own, so it goes on if you close
the assistant's app; ask again later, or watch it in the editor. A study runs
once at a time, whichever program started it (see
[Studies](plant_files.md#studies)).

In Claude Code, the assistant can also run Python itself, so it can use the
whole [public API](public_api.md) directly, including analyses no study kind
covers.

## Charts

The `chart` tool draws what a study's kind has to show, at most six charts at
once, with each chart's numbers in words so the assistant can read them:

- **a simulation in time**: the channels the assistant names of the streams it
  names, on one chart, over a time window if given, with a permit limit drawn;
- **a scenarios study run in time**: one stream, a chart per channel and a
  line per run (a run's streams are in the results' `run_index`);
- **a calibration**: the fit against the data, a chart per channel;
- **a profile**: the profile of each parameter;
- **a posterior**: each parameter's histogram;
- **an evaluation**: how the simulation met each limit, with its period means
  and worst period;
- **a sweep**: its figures against the swept parameter, each effluent mean and
  its limit unless the assistant names others of its comparison.

An evaluation's charts are drawn only while its simulation is fresh and was
run in time. For the analysis kinds, the assistant picks charts by name
(`which`). A steady state, Fisher information, a sensor ranking, an experiment
design, an evaluation's figures and a scenarios study's comparison are tables,
which it reads with `study_results`. `compare` draws one channel of one stream
from several simulation studies on one chart.

The numbers in words are taken from every saved time, however long the run. A
chart, a comparison and `query_results` say when a study's results are out of
date (its flowsheet or settings have changed since it ran, or its result files
were edited).

## Letting the assistant run Python

Other apps, Claude Desktop among them, cannot run code themselves. Start the
server with `aquakin mcp --allow-python` (in the Claude Desktop extension,
turn on **Let Claude run Python scripts** in its settings; in Claude Desktop's
config file, `"args": ["mcp", "--allow-python"]`) to add one more tool, `run_python`. With
it the assistant writes a Python script and runs it in your project folder, so
it can use any part of aquakin: a reactor fit, a sensitivity analysis, a plot
saved to a file. The tool returns what the script printed and the files it
wrote, and can keep the script in the project so you can run it again.

A script can do anything Python can on your computer, so the tool is off
unless you turn it on, and your app asks before each run. Read the script
before you approve it. A script is stopped after 5 minutes unless the
assistant asks for longer (up to an hour); a long analysis is better run as a
study.

## Watching in the editor

Keep the [flowsheet editor](plant_files.md#the-flowsheet-editor) open on the
same project while you work with the assistant: it shows each flowsheet the
assistant writes, and the studies it creates and runs, within a second or two.

## Things to ask

- "Which shipped models include phosphorus removal, and how do they differ?"
- "Describe the ASM1 parameters that control nitrification."
- "Check `flowsheet.yaml` in this folder and explain each problem it reports."
- "Add a 500 m³ anoxic tank before the first aerobic tank, then simulate a
  week of dynamic influent and compare effluent nitrate."
- "Set up a calibration of `muA` and `KNH_A` against `data/nitrification.csv`,
  run it, and tell me how well the data determine them."
- "Write a model file for ozone decay with a fast and a slow phase, and check
  it against the model format."
- "How do I find which parameters my batch data can identify?"
- "Start a project from BSM1, run its dry-weather study and chart effluent
  ammonia against a limit of 4 g N/m³."
