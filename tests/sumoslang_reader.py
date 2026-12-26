"""An independent reader of SumoSlang workbooks, to check what aquakin exports.

Written from the description of the language in Dynamita's *The Book of
SumoSlang* (https://wiki.dynamita.com/en/boss; section numbers below are its
own), not from the exporter: it shares no code with it, and reads the file, not
the exporter's objects. It covers what the exported workbooks use: the table
layout (3.1), assignments and their operators (4.1), the expandables and rules
(5.1, 5.2, 6.1, 6.2) and the plant class and instance (9.1 of the Sumo21 book).

Where the documentation leaves a reading open, the reader refuses it rather than
choosing one, so an exported file never depends on a guess: a minus sign or a
second power beside ``^`` without parentheses, and a quotient of two whole
numbers written without a decimal point.
"""

import itertools
import math
import re
import zipfile
from functools import cached_property
from xml.etree import ElementTree as ET

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

# "The SMT automatically provides protection against division by zero errors by
# adding a very small number to every quotient" (4.1.1). Its size is not given.
TINY = 1e-60


# --- the file -----------------------------------------------------------------


def read_xlsx(path):
    """``{sheet: {(row, column): text}}``, rows and columns counted from 1."""
    with zipfile.ZipFile(path) as archive:

        def part(name):
            return ET.fromstring(archive.read(name))

        strings = [
            "".join(t.text or "" for t in item.iter(f"{{{_NS['m']}}}t"))
            for item in part("xl/sharedStrings.xml")
        ]
        targets = {r.get("Id"): r.get("Target") for r in part("xl/_rels/workbook.xml.rels")}
        book = {}
        for sheet in part("xl/workbook.xml").find("m:sheets", _NS):
            cells = {}
            for cell in part(f"xl/{targets[sheet.get(_REL_ID)]}").iter(f"{{{_NS['m']}}}c"):
                letters, row = re.fullmatch(r"([A-Z]+)(\d+)", cell.get("r")).groups()
                column = 0
                for letter in letters:
                    column = 26 * column + ord(letter) - ord("A") + 1
                text = cell.find("m:v", _NS).text
                cells[int(row), column] = strings[int(text)] if cell.get("t") == "s" else text
            book[sheet.get("name")] = cells
    return book


class Table:
    """One table (3.1.1): found from its key column, it runs down and to the
    right, and here also left, while the key column and header are not empty."""

    def __init__(self, cells, row, column):
        left = column
        while (row, left - 1) in cells:
            left -= 1
        right = column
        while (row, right + 1) in cells:
            right += 1
        self.header = [cells[row, c] for c in range(left, right + 1)]
        name = left + self.header.index("Name") if "Name" in self.header else left + 1
        self.kind = cells.get((row - 1, name - 1), "")
        self.name = cells.get((row - 1, name), "")
        self.tag = cells.get((row - 1, name + 1), "")
        self.rows = []
        row += 1
        while (row, column) in cells:
            values = [cells.get((row, c), "") for c in range(left, right + 1)]
            self.rows.append(dict(zip(self.header, values, strict=True)))
            row += 1


def tables(cells, key="Symbol"):
    return [Table(cells, r, c) for (r, c), text in sorted(cells.items()) if text == key]


def rows(cells):
    return [row for table in tables(cells) for row in table.rows]


# --- expressions (4.1, 4.4) -----------------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<number>\d+\.\d+|\d+)|(?P<name>[A-Za-z]\w*(?:(?:\.\.|\.|,)[A-Za-z0-9]\w*)*)"
    r"|(?P<op><=|>=|==|!=|[-+*/^();<>]))"
)
_FUNCTIONS = {"exp": (1, math.exp), "log": (1, math.log)}
_COMPARE = {
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def flat(symbol):
    """A symbol as SUMO names it: a comma becomes an underscore."""
    return symbol.replace(",", "_")


class Expression:
    """A SumoSlang expression, parsed to a function of a name lookup."""

    def __init__(self, text):
        self.text = text
        self._tokens = self._tokenize(text)
        self.names = {flat(v) for k, v in self._tokens if k == "name"}
        self._at = 0
        self.value = self._comparison()
        if self._at != len(self._tokens):
            self._fail()

    def __call__(self, lookup):
        return self.value(lookup)

    def _tokenize(self, text):
        found, at = [], 0
        text = text.rstrip()
        while at < len(text):
            match = _TOKEN.match(text, at)
            if not match:
                raise SyntaxError(f"cannot read {text[at:]!r} in {text!r}")
            found.append((match.lastgroup, match[match.lastgroup]))
            at = match.end()
        return found

    def _fail(self):
        raise SyntaxError(f"cannot read {self.text!r} from token {self._at}")

    def _peek(self):
        return self._tokens[self._at] if self._at < len(self._tokens) else (None, None)

    def _take(self, *ops):
        kind, text = self._peek()
        if kind == "op" and text in ops:
            self._at += 1
            return text
        return None

    def _expect(self, op):
        if not self._take(op):
            self._fail()

    def _comparison(self):
        left = self._sum()
        op = self._take(*_COMPARE)
        if not op:
            return left
        right, compare = self._sum(), _COMPARE[op]
        return lambda look: compare(left(look), right(look))

    def _sum(self):
        left = self._product()
        while op := self._take("+", "-"):
            left = self._binary(op, left, self._product())
        return left

    def _product(self):
        left = self._signed()
        while op := self._take("*", "/"):
            left = self._binary(op, left, self._signed())
        return left

    def _signed(self):
        if self._take("-"):
            operand = self._power(after_sign=True)
            return lambda look: -operand(look)
        return self._power()

    def _power(self, after_sign=False):
        base = self._atom()
        if not self._take("^"):
            return base
        if after_sign or self._peek() == ("op", "-"):
            raise SyntaxError(f"a sign beside ^ in {self.text!r}")
        exponent = self._atom()
        if self._peek() == ("op", "^"):
            raise SyntaxError(f"a chained ^ in {self.text!r}")
        return lambda look: base(look) ** exponent(look)

    def _binary(self, op, a, b):
        if op == "+":
            return lambda look: a(look) + b(look)
        if op == "-":
            return lambda look: a(look) - b(look)
        if op == "*":
            return lambda look: a(look) * b(look)

        def quotient(look):
            top, bottom = a(look), b(look)
            if isinstance(top, int) and isinstance(bottom, int):
                raise SyntaxError(f"a quotient of whole numbers in {self.text!r}")
            return top / (bottom + TINY)

        return quotient

    def _atom(self):
        kind, text = self._peek()
        if kind == "number":
            self._at += 1
            number = float(text) if "." in text else int(text)
            return lambda look: number
        if kind == "name":
            self._at += 1
            if self._take("("):
                return self._function(text)
            name = flat(text)
            return lambda look: look(name)
        self._expect("(")
        inner = self._comparison()
        self._expect(")")
        return inner

    def _function(self, name):
        self.names.discard(name)
        arguments = [self._comparison()]
        while self._take(";"):
            arguments.append(self._comparison())
        self._expect(")")
        if name == "If" and len(arguments) == 3:
            test, yes, no = arguments
            return lambda look: yes(look) if test(look) else no(look)
        count, function = _FUNCTIONS.get(name, (0, None))
        if count != len(arguments):
            raise SyntaxError(f"no function {name} of {len(arguments)} arguments")
        return lambda look: function(*(a(look) for a in arguments))


# --- a model workbook (2.2) -----------------------------------------------------


class Model:
    """The rows of a model workbook, by worksheet."""

    def __init__(self, path):
        book = read_xlsx(path)
        self.components = rows(book["Components"])
        self.parameters = rows(book["Parameters"])
        self.variables = rows(book["Calculated variables"])
        (matrix, *_) = tables(book["Model"])
        self.processes = matrix.rows
        self.sheets = {
            "SV": self.components,
            "Components": self.components,
            "PAR": self.parameters,
            "CVAR": self.variables,
        }


# --- a process unit (2.3, 5) ------------------------------------------------------


def _rules(text):
    """``{rule: arguments}`` of a Rule cell; the rules are ANDed (5.2)."""
    found = {}
    for name, arguments in re.findall(r"([\w-]+)\(([^)]*)\)", text):
        found[name] = [a.strip() for a in arguments.split(";")]
    return found


def _constant(text):
    number = float(text)
    return lambda look: number


class Unit:
    """One process unit: its assignments after expansion, valued on request."""

    def __init__(self, path, model):
        book = read_xlsx(path)
        self.model = model
        self.ports = {
            row["Symbol"]: row["Direction"]
            for table in tables(book["Unit"])
            if table.kind == "Port"
            for row in table.rows
        }
        self.start = {}
        self.code = {}
        for row in rows(book.get("Parameters", {})):
            self.code.update(self._expand(row, row["Default"]))
        self.settings = set(self.code)
        for table in tables(book["Code"]):
            target = self.start if table.tag == "Codelocation(ZeroTime)" else self.code
            for row in table.rows:
                for symbol, text in self._expand(row, row["Expression"]).items():
                    assert symbol not in target, f"{symbol} is assigned twice in {path}"
                    target[symbol] = text
        self.states = [
            c["Symbol"] for c in model.components if f"d{c['Symbol']}_dt" in self.code
        ]
        self._parsed = {}

    def expression(self, symbol):
        if symbol not in self._parsed:
            table = self.code if symbol in self.code else self.start
            text = table[symbol] or "0.0"
            if symbol in self.settings:
                # A parameter's number may be a cell Excel stores as 1E-50 (figure 19).
                self._parsed[symbol] = _constant(text)
            else:
                self._parsed[symbol] = Expression(text)
        return self._parsed[symbol]

    def _expand(self, row, expression):
        """``{symbol: expression}`` with every expandable replaced (5.3, 6.1)."""
        symbol, expression = row["Symbol"], expression.strip('"')
        rules = _rules(row.get("Rule", ""))
        summed = rules.get("sum") == ["MODEL.Model.j"]
        by_process = "MODEL.Model.j" in symbol
        rest = symbol.replace("MODEL.Model.j", "")
        kind = next((k for k in ("SV", "PAR", "CVAR") if re.search(rf"{k}(?![A-Za-z])", rest)), None)
        lines = [{}] if kind is None else self.model.sheets[kind]
        if kind == "SV":
            lines = self._filtered(lines, rules, liquid="L.SV" in symbol)
        processes = self.model.processes if by_process else [{}]
        out = {}
        for process, line in itertools.product(processes, lines):
            name = self._replace(symbol, kind, line, process)
            if summed:
                terms = [self._replace(expression, kind, line, p) for p in self.model.processes]
                text = " + ".join(terms)
            else:
                text = self._replace(expression, kind, line, process)
            out[flat(name)] = text
        return out

    @staticmethod
    def _filtered(lines, rules, liquid):
        keep = dict(rules)
        exempt = keep.pop("Exempt", [])
        keep.pop("sum", None)
        if liquid:
            keep["Phase"] = ["L"]
        unknown = set(keep) - {"Phase", "Handling"}
        assert not unknown, f"rules {unknown} are not read here"
        return [
            line
            for line in lines
            if line["Symbol"] not in exempt
            and all(line[column] in values for column, values in keep.items())
        ]

    def _replace(self, text, kind, line, process):
        def triplet(match):
            sheet, column = match.groups()
            if sheet != "Model":
                assert self.model.sheets[sheet] is self.model.sheets[kind], match[0]
                return line[column]
            return process[line["Symbol"] if column == "SV" else column]

        text = re.sub(r"MODEL\.(\w+)\.([A-Za-z]+(?: [a-z]+)*)", triplet, text)
        if kind == "SV":
            text = re.sub(r"(?:(?<![A-Za-z])L\.|(?<=d)L\.)?SV(?![A-Za-z])", line["Symbol"], text)
        elif kind is not None:
            text = re.sub(rf"\b{kind}\b", line["Symbol"], text)
        return text


# --- a plant (9.1 of the Sumo21 book) ----------------------------------------------


class Plant:
    """The units of a plant class joined by its pipes, with an instance's model.

    ``settings`` overrides parameters, by ``"Unit name..symbol"``.
    """

    def __init__(self, folder, instance, settings=None):
        def find(name):
            (path,) = folder.rglob(f"{name}.xlsx")
            return path

        sheet = tables(read_xlsx(find(instance))["Unit"])
        (plant,) = [t.rows[0] for t in sheet if t.kind == "Instance"]
        (model,) = [t.rows[0]["Value"] for t in sheet if t.kind == "Model"]
        self.model = Model(find(model))
        structure = read_xlsx(find(plant["Class"]))["Structure"]
        (units,) = tables(structure, key="Unit component")
        self.units = {
            row["Unit name"]: Unit(find(row["Unit component"]), self.model) for row in units.rows
        }
        self.sources = {
            tuple(pipe["To"].split("..")): tuple(pipe["From"].split(".."))
            for table in tables(structure)
            if table.kind == "Internal connection"
            for pipe in table.rows
        }
        self.settings = {}
        for name, value in (settings or {}).items():
            unit, symbol = name.split("..")
            assert symbol in self.units[unit].settings, f"{name} is not a parameter"
            self.settings[unit, symbol] = float(value)

    @cached_property
    def states(self):
        """Every ``(unit, component)`` that has a derivative."""
        return [(name, s) for name, unit in self.units.items() for s in unit.states]

    def initial(self):
        look = _Values(self, {}, start=True)
        return [look(unit, symbol) for unit, symbol in self.states]

    def values(self, state):
        """A lookup ``(unit, symbol) -> value`` at a state in the order of ``states``."""
        return _Values(self, dict(zip(self.states, state, strict=True)))

    def rhs(self, state):
        look = self.values(state)
        return [look(unit, f"d{symbol}_dt") for unit, symbol in self.states]


class _Values:
    """The variables of a plant at one state, each worked out once."""

    def __init__(self, plant, known, start=False):
        self._plant = plant
        self._start = start
        self._known = {**plant.settings, **known}

    def __call__(self, unit, symbol):
        key = (unit, symbol)
        if key not in self._known:
            self._known[key] = float(self._work_out(unit, symbol))
        return self._known[key]

    def _work_out(self, unit, symbol):
        code = self._plant.units[unit]
        assigned = code.start if self._start and symbol in code.start else code.code
        if symbol in assigned:
            return code.expression(symbol)(lambda name: self(unit, name))
        port, _, name = symbol.partition("..")
        if code.ports.get(port) == "in":
            source, outlet = self._plant.sources[unit, port]
            return self(source, f"{outlet}..{name}")
        raise KeyError(f"Variable {unit}..{symbol} not found in model equation")
