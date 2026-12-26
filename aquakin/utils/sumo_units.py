"""Process units that run an exported model in SUMO: a feed, a tank, a drain.

SUMO's own library units expect the quantities its own models define, so a model
exported from aquakin needs units of its own. :func:`write_sumo_process_code`
writes the model's workbook and three plain units beside it, in the folder
layout SUMO reads user code from (``My Process Code``):

- ``aquakin influent``: a constant flow and composition;
- ``aquakin tank``: a completely mixed tank of constant volume, with oxygen
  transfer ``kLa * (saturation - concentration)`` where the model has oxygen. At
  no flow it is a batch test;
- ``aquakin effluent``: the end of the line.

It also writes the plant class and plant instance workbooks that join the three,
which SUMO's translator reads from the command line without a drawing. The unit
code follows the worked tutorials in Dynamita's *SumoSlang for Dummies*
(https://wiki.dynamita.com/en/sumoslang-for-dummies).
"""

from __future__ import annotations

import struct
from os import PathLike
from pathlib import Path

from aquakin.utils.sumo_model import SumoModel, check_file_name, sumo_table
from aquakin.utils.xlsx import RichText, Rows, write_xlsx

INFLUENT, TANK, EFFLUENT = "aquakin influent", "aquakin tank", "aquakin effluent"

_CODE = ("Symbol", "Name", "Expression", "Unit", "Decimals", "Rule", "Principle/comment")
_PARAMETERS = ("Symbol", "Name", "Default", "Low limit", "High limit", "Unit", "Decimals")
_PARAMETERS += ("Rule", "Principle/comment")
_FLOW, _VOLUME = "m3.d-1", "m3"
_LARGE = 1.0e12

_RATE = RichText((("r", False), ("MODEL.Model.j", True)))
_COEFFICIENT = RichText((("v", False), ("MODEL.Model.j,SV", True)))
_CONTRIBUTION = RichText((*_COEFFICIENT.runs, (" * ", False), *_RATE.runs))


def _code_sheet(*tables: tuple[str, str, list[list]]) -> Rows:
    rows: list[list] = [[]]
    for name, location, body in tables:
        rows += sumo_table(name, f"Codelocation({location})", _CODE, body)
    return rows


def _unit_sheet(ports: list[tuple[str, str, str, str]], image: str) -> Rows:
    header = ("Symbol", "Name", "Position", "Phase", "Direction", "Image", "Size", "Rule")
    body = [[symbol, name, at, "L", way, "L", 24] for symbol, name, at, way in ports]
    connections = sumo_table("Connections", "", (*header, "Comments"), body, kind="Port")
    appearance = [["Default", None, image], ["CustomSize", None, "159x68"]]
    header = ("Symbol", "Name", "Value", "Rule")
    drawing = sumo_table("Appearance", "", header, appearance, kind="Appearance")
    return [[], *connections, *_model_table(), *drawing]


def _model_table() -> Rows:
    header = ("Symbol", "Name", "Valid", "Invalid", "Rule", "Comments")
    return sumo_table("Models", "", header, [["MODEL", "Biokinetic model"]], kind="Model")


def _popup_sheet(port: str, model: SumoModel) -> Rows:
    header = ("Symbol", "Name", "Value", "Unit", "Decimals", "Rule", "Principle/comment")
    body = [[f"{port}Q", "Flow rate"]]
    body += [[f"{port}{c.symbol}", c.name] for c in model.components]
    return [[], *sumo_table("General", "Location(Unit)", header, body)]


def _concentrations(suffix: str, what: str, column: str) -> list:
    """The parameter row that gives every component a value from ``column`` of the
    model's Components sheet."""
    default = f'"MODEL.Components.{column}"'
    return [f"SV_{suffix}", f"MODEL.SV.Name {what}", default, 0, _LARGE, "MODEL.SV.Unit", 4]


def _influent(model: SumoModel, flow: float) -> dict[str, Rows]:
    return {
        "Parameters": [
            [],
            *sumo_table("Flow", "", _PARAMETERS, [["Q", "Flow rate", flow, 0, _LARGE, _FLOW, 2]]),
            *sumo_table(
                "Influent concentrations",
                "",
                _PARAMETERS,
                [_concentrations("inf", "influent concentration", "Influent")],
            ),
        ],
        "Code": _code_sheet(
            (
                "Mapping",
                "Dynamic",
                [
                    ["outp..Q", "Flow rate", "Q", _FLOW],
                    ["outp..SV", "MODEL.SV.Name", "SV_inf", "MODEL.SV.Unit", None, "Phase(L)"],
                ],
            )
        ),
        "Popup": _popup_sheet("outp..", model),
    }


def _tank(model: SumoModel, volume: float, oxygen: str | None, kla: float) -> dict[str, Rows]:
    tables = [
        ["Initial concentrations", [_concentrations("0", "initially", "Initial concentration")]],
        ["Hydraulics", [["L.V", "Liquid volume", volume, 0, _LARGE, _VOLUME, 2]]],
        [
            "Model parameters",
            [
                ["PAR", "MODEL.PAR.Name", "MODEL.PAR.Default", '"MODEL.PAR.Low limit"']
                + ['"MODEL.PAR.High limit"', "MODEL.PAR.Unit"]
            ],
        ],
    ]
    transport = "(inp..Q * inp..{0}) / L.V - (outp..Q * outp..{0}) / L.V + rate_{0}"
    rule, oxygen_balance = "Handling(Integrated)", []
    if oxygen is not None:
        saturation = f"{oxygen}_sat"
        aeration = [
            ["kLa", "Oxygen transfer coefficient", kla, 0, _LARGE, "d-1", 2],
            [saturation, "Oxygen saturation concentration", 8, 0, _LARGE, "g O2.m-3", 2],
        ]
        tables.insert(2, ["Aeration", aeration])
        rule += f"; Exempt({oxygen})"
        aerated = f"{transport.format(oxygen)} + kLa * ({saturation} - {oxygen})"
        oxygen_balance = [[f"d{oxygen}_dt", "Oxygen mass balance", aerated, "g.m-3.d-1"]]
    balances = [
        ["dL.SV_dt", "MODEL.SV.Name mass balance", transport.format("L.SV"), "g.m-3.d-1"]
        + [None, rule],
        *oxygen_balance,
    ]
    parameters: list[list] = [[]]
    for name, body in tables:
        parameters += sumo_table(name, "", _PARAMETERS, body)
    integrated = [None, "Handling(Integrated)"]
    code = _code_sheet(
        (
            "Initialization",
            "ZeroTime",
            [["SV", "MODEL.SV.Name", "SV_0", "MODEL.SV.Unit", *integrated]],
        ),
        (
            "Calculated variables",
            "Dynamic",
            [["CVAR", "MODEL.CVAR.Name", "MODEL.CVAR.Expression", "MODEL.CVAR.Unit"]],
        ),
        (
            "Gujer matrix",
            "Dynamic",
            [
                [_RATE, "MODEL.Model.Name", "MODEL.Model.Rate", "MODEL.Model.Unit"],
                [_COEFFICIENT, "Stoichiometry coefficient", "MODEL.Model.SV"],
                ["rate_SV", "MODEL.SV.Name rate", _CONTRIBUTION, "g.m-3.d-1", None]
                + ["sum(MODEL.Model.j)"],
            ],
        ),
        ("Reactor mass balances", "Dynamic", balances),
        (
            "Mapping",
            "Dynamic",
            [
                ["outp..Q", "Outflow", "inp..Q", _FLOW],
                ["outp..SV", "MODEL.SV.Name", "SV", "MODEL.SV.Unit", None, "Phase(L)"],
            ],
        ),
    )
    return {"Parameters": parameters, "Code": code, "Popup": _popup_sheet("outp..", model)}


def _image() -> bytes:
    """A plain blue rectangle as an Enhanced Metafile, SUMO's drawing format."""
    width, height = 159, 68

    def record(kind: int, *values: int) -> bytes:
        return struct.pack(f"<II{len(values)}i", kind, 8 + 4 * len(values), *values)

    body = [
        record(39, 1, 0, 0x00C07030, 0),  # a solid brush, colour 0x00BBGGRR
        record(37, 1),  # select it
        record(43, 8, 8, width - 8, height - 8),  # rectangle
        record(14, 0, 16, 20),  # end of file
    ]
    size = 88 + sum(map(len, body))
    bounds = (0, 0, width - 1, height - 1)
    frame = tuple(26 * edge for edge in bounds)  # hundredths of a millimetre at 96 dpi
    header = struct.pack(
        "<II4i4i4sIIIHHIII2i2i",
        *(1, 88, *bounds, *frame, b" EMF", 0x00010000, size, len(body) + 1, 2, 0),
        *(0, 0, 0, 1920, 1080, 508, 286),
    )
    return header + b"".join(body)


def _write_unit(folder: Path, name: str, unit: Rows, sheets: dict[str, Rows]) -> None:
    folder = folder / name
    folder.mkdir(parents=True, exist_ok=True)
    write_xlsx(folder / f"{name}.xlsx", {"Unit": unit, **sheets})
    group = [
        ["SortingPriority", "Sorting priority on Configure upper left panel", 920],
        ["DefaultUnit", "Defines interface and default option choices", name],
    ]
    info = [[], *sumo_table("Group info", "", ("Symbol", "Name", "Value", "Rule"), group)]
    write_xlsx(folder / f"{name} Group Info.xlsx", {"Unit": info})
    (folder / f"{name} image.emf").write_bytes(_image())


def _write_plant_class(folder: Path) -> None:
    """The three units in line, as a plant class."""
    names = {INFLUENT: "Influent", TANK: "Tank", EFFLUENT: "Effluent"}
    header = ("Unit name", "Label", "Models")
    units = [[unit, name, name, "MODEL"] for unit, name in names.items()]
    pipes = [
        ["feedpipe", None, "Influent..outp", "Tank..inp"],
        ["drainpipe", None, "Tank..outp", "Effluent..eff"],
    ]
    ends = ("Symbol", "Label", "From", "To")
    structure = [
        [],
        *sumo_table("aquakin test plant", "", ("Unit component", *header), units),
        *sumo_table("Pipes", "", ends, pipes, kind="Internal connection"),
        *sumo_table("Pipes to outside", "", ends, [], kind="External connection"),
    ]
    empty: Rows = [["Nothing here"]]
    (folder / "Plant classes").mkdir(parents=True, exist_ok=True)
    write_xlsx(
        folder / "Plant classes" / "aquakin test class.xlsx",
        {
            "Unit": [[], *_model_table()],
            "Parameters": empty,
            "Structure": structure,
            "Code": empty,
        },
    )


def write_sumo_instance(folder: str | PathLike, name: str) -> None:
    """Write the plant instance that runs a model in the three units.

    Parameters
    ----------
    folder : str or path-like
        A folder :func:`write_sumo_process_code` wrote.
    name : str
        The model's name in SUMO. The file is ``Plant instances/<name> test.xlsx``.
    """
    instance = [
        [],
        *sumo_table(
            "aquakin test instance",
            "",
            ("Symbol", "Name", "Class", "Comments"),
            [["Plant", "Plant", "aquakin test class"]],
            kind="Instance",
        ),
        *sumo_table(
            "Biokinetic model",
            "",
            ("Symbol", "Name", "Value", "Rule", "Comments"),
            [["MODEL", "Biokinetic model", name]],
            kind="Model",
        ),
    ]
    folder = Path(folder) / "Plant instances"
    folder.mkdir(parents=True, exist_ok=True)
    write_xlsx(folder / f"{name} test.xlsx", {"Unit": instance})


def write_sumo_process_code(
    model: SumoModel,
    folder: str | PathLike,
    name: str,
    *,
    oxygen: str | None = None,
    flow: float = 1000.0,
    volume: float = 1000.0,
    kla: float = 0.0,
) -> None:
    """Write a model and the units that run it, laid out as SUMO's ``My Process Code``.

    Parameters
    ----------
    model : SumoModel
        The model (:func:`~aquakin.utils.sumo_model.sumo_model`).
    folder : str or path-like
        Where to write; made if missing. Copy its contents into SUMO's
        ``My Process Code`` folder.
    name : str
        The name to give the model in SUMO.
    oxygen : str, optional
        The symbol of the component the tank's aeration transfers; without it the
        tank has no aeration.
    flow, volume, kla : float
        The defaults of the influent's flow (m3/d), the tank's volume (m3) and its
        oxygen transfer coefficient (1/d).

    Raises
    ------
    ValueError
        If ``name`` is not one SUMO accepts, or the model has no component
        ``oxygen``.
    """
    symbols = [c.symbol for c in model.components]
    if oxygen is not None and oxygen not in symbols:
        raise ValueError(f"The model has no component '{oxygen}'; it has {', '.join(symbols)}.")
    folder = Path(folder)
    workbook = folder / "Model base" / "My Model Category" / f"{name}.xlsx"
    check_file_name(workbook)
    workbook.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx(workbook, model.sheets())
    units = folder / "Process units" / "My Process Unit Category"
    feed, drain = ("outp", "Output", "96;40", "out"), ("eff", "Input", "4;40", "in")
    inlet = ("inp", "Input", "4;40", "in")
    for unit, ports, sheets in (
        (INFLUENT, [feed], _influent(model, flow)),
        (TANK, [inlet, feed], _tank(model, volume, oxygen, kla)),
        (EFFLUENT, [drain], {"Code": [["Nothing here"]], "Popup": _popup_sheet("eff..", model)}),
    ):
        _write_unit(units, unit, _unit_sheet(ports, f"{unit} image.emf"), sheets)
    _write_plant_class(folder)
    write_sumo_instance(folder, name)
