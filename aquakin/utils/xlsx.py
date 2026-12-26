"""Write a plain Excel workbook (``.xlsx``) with the standard library alone.

An ``.xlsx`` file is a zip archive of XML parts (ECMA-376). :func:`write_xlsx`
writes the few a workbook of text and numbers needs: shared strings (what Excel
itself writes, so a reader that knows only those can read the file), subscripts
within a cell, one header style, and column widths. It writes no formulas.

The same cells give the same bytes: the archive carries a fixed date.
"""

from __future__ import annotations

import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from xml.sax.saxutils import escape

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_TYPES = "application/vnd.openxmlformats-officedocument.spreadsheetml"

# Excel's own limits: a longer text is cut, or the file is reported as damaged.
MAX_CELL_TEXT = 32767
MAX_SHEET_NAME = 31

_NOT_IN_SHEET_NAME = re.compile(r"[\[\]:*?/\\]")
_NOT_IN_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_WIDEST_COLUMN = 60


@dataclass(frozen=True)
class RichText:
    """A cell's text with parts of it written as a subscript.

    Attributes
    ----------
    runs : tuple of (str, bool)
        The text in order, each piece with whether it is a subscript.
    """

    runs: tuple[tuple[str, bool], ...]

    def __str__(self) -> str:
        return "".join(text for text, _ in self.runs)


@dataclass(frozen=True)
class Header:
    """A cell written in the header style (bold on a shaded background)."""

    text: str


Cell = str | float | int | RichText | Header | None
Rows = Sequence[Sequence[Cell]]


def column_letters(index: int) -> str:
    """The letters of a column counted from 1 (``1`` is ``A``, ``28`` is ``AB``)."""
    letters = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


class _Strings:
    """The workbook's shared strings, each stored once."""

    def __init__(self) -> None:
        self._index: dict[str, int] = {}
        self.uses = 0

    def add(self, item: str) -> int:
        self.uses += 1
        return self._index.setdefault(item, len(self._index))

    def xml(self) -> str:
        items = "".join(f"<si>{item}</si>" for item in self._index)
        return (
            f'<sst xmlns="{_MAIN}" count="{self.uses}" '
            f'uniqueCount="{len(self._index)}">{items}</sst>'
        )


def _checked(text: str, where: str) -> str:
    if len(text) > MAX_CELL_TEXT:
        raise ValueError(
            f"Cell {where} has {len(text)} characters; an Excel cell holds {MAX_CELL_TEXT}."
        )
    if _NOT_IN_XML.search(text):
        raise ValueError(f"Cell {where} has a control character, which a workbook cannot hold.")
    return escape(text)


def _text_item(cell: str | RichText | Header, where: str) -> str:
    if isinstance(cell, RichText):
        _checked(str(cell), where)
        subscript = '<rPr><vertAlign val="subscript"/><sz val="11"/><rFont val="Calibri"/></rPr>'
        return "".join(
            f'<r>{subscript if sub else ""}<t xml:space="preserve">{escape(text)}</t></r>'
            for text, sub in cell.runs
        )
    text = cell.text if isinstance(cell, Header) else cell
    return f'<t xml:space="preserve">{_checked(text, where)}</t>'


def _cell_xml(cell: Cell, reference: str, where: str, strings: _Strings) -> str:
    if cell is None or cell == "":
        return ""
    if isinstance(cell, (str, RichText, Header)):
        style = ' s="1"' if isinstance(cell, Header) else ""
        return f'<c r="{reference}"{style} t="s"><v>{strings.add(_text_item(cell, where))}</v></c>'
    number = float(cell)
    if not math.isfinite(number):
        raise ValueError(f"Cell {where} is {number}, which a workbook cannot hold.")
    # A whole number without its ".0", as Excel writes it: an index read as text is "1".
    digits = str(int(number)) if number.is_integer() else repr(number)
    return f'<c r="{reference}"><v>{digits}</v></c>'


def _widths(rows: Rows) -> str:
    widest: dict[int, int] = {}
    for row in rows:
        for column, cell in enumerate(row, start=1):
            if cell is not None:
                text = cell.text if isinstance(cell, Header) else str(cell)
                widest[column] = max(widest.get(column, 8), len(text) + 2)
    columns = "".join(
        f'<col min="{c}" max="{c}" width="{min(w, _WIDEST_COLUMN)}" customWidth="1"/>'
        for c, w in sorted(widest.items())
    )
    return f"<cols>{columns}</cols>" if columns else ""


def _sheet_xml(name: str, rows: Rows, strings: _Strings) -> str:
    body = []
    for number, row in enumerate(rows, start=1):
        cells = "".join(
            _cell_xml(
                cell,
                f"{column_letters(column)}{number}",
                f"{column_letters(column)}{number} of sheet '{name}'",
                strings,
            )
            for column, cell in enumerate(row, start=1)
        )
        if cells:
            body.append(f'<row r="{number}">{cells}</row>')
    return (
        f'<worksheet xmlns="{_MAIN}">{_widths(rows)}'
        f"<sheetData>{''.join(body)}</sheetData></worksheet>"
    )


def _check_sheet_names(names: Sequence[str]) -> None:
    if not names:
        raise ValueError("A workbook needs at least one sheet.")
    for name in names:
        if not name or len(name) > MAX_SHEET_NAME or _NOT_IN_SHEET_NAME.search(name):
            raise ValueError(
                f"'{name}' is not a worksheet name: use 1 to {MAX_SHEET_NAME} characters, "
                r"none of [ ] : * ? / \."
            )


def _styles_xml() -> str:
    font = '<sz val="11"/><name val="Calibri"/><family val="2"/>'
    return (
        f'<styleSheet xmlns="{_MAIN}">'
        f'<fonts count="2"><font>{font}</font><font><b/>{font}</font></fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/>'
        '<bgColor indexed="64"/></patternFill></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>'
        '</cellStyleXfs><cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" '
        'applyFill="1"/></cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )


def _package_parts(names: Sequence[str]) -> dict[str, str]:
    """The parts that name the others: content types, relationships, workbook."""
    count = len(names)
    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{_TYPES}.worksheet+xml"/>'
        for i in range(1, count + 1)
    )
    sheets = "".join(
        f'<sheet name="{escape(name, {chr(34): "&quot;"})}" sheetId="{i}" r:id="rId{i}"/>'
        for i, name in enumerate(names, start=1)
    )
    targets = [("worksheet", f"worksheets/sheet{i}.xml") for i in range(1, count + 1)]
    targets += [("styles", "styles.xml"), ("sharedStrings", "sharedStrings.xml")]
    links = "".join(
        f'<Relationship Id="rId{i}" Type="{_REL}/{kind}" Target="{target}"/>'
        for i, (kind, target) in enumerate(targets, start=1)
    )
    return {
        "[Content_Types].xml": (
            f'<Types xmlns="{_PACKAGE}/content-types">'
            '<Default Extension="rels" '
            'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/xl/workbook.xml" ContentType="{_TYPES}.sheet.main+xml"/>'
            f"{overrides}"
            f'<Override PartName="/xl/styles.xml" ContentType="{_TYPES}.styles+xml"/>'
            f'<Override PartName="/xl/sharedStrings.xml" '
            f'ContentType="{_TYPES}.sharedStrings+xml"/></Types>'
        ),
        "_rels/.rels": (
            f'<Relationships xmlns="{_PACKAGE}/relationships">'
            f'<Relationship Id="rId1" Type="{_REL}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"
        ),
        "xl/workbook.xml": (
            f'<workbook xmlns="{_MAIN}" xmlns:r="{_REL}"><sheets>{sheets}</sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            f'<Relationships xmlns="{_PACKAGE}/relationships">{links}</Relationships>'
        ),
    }


def _document(content: str) -> bytes:
    """An XML part as a file: its declaration, then its one element."""
    declaration = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    return f"{declaration}\n{content}".encode()


def write_xlsx(path: str | PathLike, sheets: Mapping[str, Rows]) -> None:
    """Write ``sheets`` to ``path`` as an Excel workbook, replacing any file there.

    Parameters
    ----------
    path : str or path-like
        The file to write.
    sheets : mapping of str to sequence of rows
        Each worksheet's name and its rows from row 1, each row its cells from
        column A. A cell is text (never read as a formula), a finite number, a
        :class:`RichText`, a :class:`Header`, or None or ``""`` for an empty one.

    Raises
    ------
    ValueError
        If there is no sheet, a sheet name or a cell's text is one Excel does not
        accept, or a number is not finite.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "book.xlsx"
    >>> write_xlsx(path, {"Parameters": [[Header("Symbol"), Header("Value")], ["Y_H", 0.67]]})
    """
    names = list(sheets)
    _check_sheet_names(names)
    strings = _Strings()
    worksheets = {
        f"xl/worksheets/sheet{i}.xml": _sheet_xml(name, sheets[name], strings)
        for i, name in enumerate(names, start=1)
    }
    parts = {
        **_package_parts(names),
        **worksheets,
        "xl/styles.xml": _styles_xml(),
        "xl/sharedStrings.xml": strings.xml(),
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for part, content in parts.items():
            info = zipfile.ZipInfo(part, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, _document(content))
