"""The standard-library workbook writer, read back by an independent reader."""

import zipfile

import openpyxl
import pytest

from aquakin.utils.xlsx import Header, RichText, column_letters, write_xlsx
from tests.sumoslang_reader import read_xlsx

ROWS = [
    [Header("Symbol"), "Value <&> \"q\"", None, 3],
    [],
    ["", 0.1, 1e-50, -2.0, "  padded "],
    [RichText((("r", False), ("MODEL.j", True))), "=1+1"],
]
CELLS = {
    (1, 1): "Symbol",
    (1, 2): 'Value <&> "q"',
    (1, 4): 3,
    (3, 2): 0.1,
    (3, 3): 1e-50,
    (3, 4): -2,
    (3, 5): "  padded ",
    (4, 1): "rMODEL.j",
    (4, 2): "=1+1",
}


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "book.xlsx"
    write_xlsx(path, {"First": ROWS, "A & B": [["x"]]})
    return path


def test_openpyxl_reads_the_cells_written(book):
    workbook = openpyxl.load_workbook(book)
    found = {
        (cell.row, cell.column): cell.value
        for row in workbook["First"].iter_rows()
        for cell in row
        if cell.value is not None
    }
    assert found == CELLS
    assert workbook["A & B"]["A1"].value == "x"
    assert workbook["First"]["A1"].font.bold
    assert not workbook["First"]["B1"].font.bold


def test_a_subscript_is_written_as_one(book):
    cell = openpyxl.load_workbook(book, rich_text=True)["First"]["A4"].value
    assert [getattr(run, "font", None) and run.font.vertAlign for run in cell] == [
        None,
        "subscript",
    ]


def test_a_whole_number_is_written_without_a_point(book):
    cells = read_xlsx(book)["First"]
    assert (cells[1, 4], cells[3, 4], cells[3, 2]) == ("3", "-2", "0.1")


def test_the_same_cells_give_the_same_bytes(tmp_path):
    paths = [tmp_path / "a.xlsx", tmp_path / "b.xlsx"]
    for path in paths:
        write_xlsx(path, {"First": ROWS})
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_a_repeated_text_is_stored_once(tmp_path):
    write_xlsx(tmp_path / "book.xlsx", {"S": [["x", "x"], ["y", "x"]]})
    with zipfile.ZipFile(tmp_path / "book.xlsx") as archive:
        strings = archive.read("xl/sharedStrings.xml").decode()
    assert 'count="4" uniqueCount="2"' in strings


def test_column_letters_pass_z():
    assert [column_letters(i) for i in (1, 26, 27, 52, 53, 703)] == [
        "A",
        "Z",
        "AA",
        "AZ",
        "BA",
        "AAA",
    ]


@pytest.mark.parametrize(
    ("sheets", "message"),
    [
        ({}, "at least one sheet"),
        ({"a/b": []}, "'a/b' is not a worksheet name"),
        ({"x" * 32: []}, "is not a worksheet name"),
        ({"S": [[None, float("nan")]]}, "Cell B1 of sheet 'S' is nan"),
        ({"S": [["x" * 32768]]}, "Cell A1 of sheet 'S' has 32768 characters"),
        ({"S": [["a\x00b"]]}, "Cell A1 of sheet 'S' has a control character"),
    ],
)
def test_what_a_workbook_cannot_hold_is_refused(tmp_path, sheets, message):
    with pytest.raises(ValueError, match=message):
        write_xlsx(tmp_path / "book.xlsx", sheets)
