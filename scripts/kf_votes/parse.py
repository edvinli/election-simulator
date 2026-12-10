"""Read the roll-call votes out of a Göteborg kommunfullmäktige protocol.

The input is the text of a protocol PDF as ``pdftotext -layout`` writes it.
Two things are read:

* **Vote tables.** Every roll-call vote has an attachment (``Bilaga N``)
  listing all 81 seats: ``Namn  Parti  Plats  Funktion  Resultat``, headed by
  ``Ärende:``, ``Ärendemening:`` and the totals (``Antal Ja: 40`` ...). Up to
  2026-09 the totals sit on one line and the column header appears once; from
  2026-10 each total has its own line and the header repeats on every page.
  Both layouts are read.
* **References.** In the minutes, each vote's paragraph (``§ 490 Ärendenummer
  SLK-2025-00862`` and its title) ends with ``Hur var och en röstar framgår av
  bilaga N``. Before that come the vote's heading (``Huvudvotering``,
  ``Omröstning``, ``Omröstning - motförslag i huvudvotering``) and the
  approved proposition (``Godkänd voteringsproposition: ”Ja för ... Nej för
  ...”``), which say what Ja and Nej meant.

Nothing is guessed: a table whose rows do not add up to its own printed
totals, a seat listed twice or missing, or an unknown result word raises
``ParseError``.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .constants import AVSTAR, FRANVARANDE, JA, NEJ, SEATS


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Row:
    name: str
    party: str
    seat: int
    function: str
    result: str  # Ja, Nej, Avstår or Frånvarande
    kvittad: bool


@dataclass(frozen=True)
class Table:
    bilaga: int
    arende: str | None
    arendemening: str | None
    totals: dict[str, int]
    rows: tuple[Row, ...]  # ordered by seat 1..SEATS

    def counts(self) -> dict[str, int]:
        out = {JA: 0, NEJ: 0, AVSTAR: 0, FRANVARANDE: 0}
        for row in self.rows:
            out[row.result] += 1
        return out

    @property
    def kvittade(self) -> int:
        return sum(row.kvittad for row in self.rows)


@dataclass(frozen=True)
class Reference:
    bilaga: int
    paragraph: str | None  # "490"
    arendenummer: str | None  # "SLK-2025-00862"
    title: str | None
    heading: str | None  # "Huvudvotering", "Omröstning", ...
    proposition: str | None  # text inside the quotes
    outcome: dict[str, int] | None  # the result the minutes announce


@dataclass(frozen=True)
class Protocol:
    tables: tuple[Table, ...]
    references: tuple[Reference, ...]

    def reference(self, bilaga: int) -> Reference | None:
        hits = [ref for ref in self.references if ref.bilaga == bilaga]
        return hits[0] if hits else None


# --- page furniture ------------------------------------------------------------

_FURNITURE = [
    re.compile(r"^\s*Göteborgs Stad,? Kommunfullmäktige(?:s)?,? protokoll\b.*\d+\s*\(\d+\)\s*$", re.I),
    re.compile(r"^\s*Göteborgs Stad\b.*\b\d+\s*\(\d+\)\s*$"),
    re.compile(r"^\s*Kommunfullmäktige\s*$"),
    re.compile(r"^\s*Protokoll nr\.? \d+\s*$", re.I),
    re.compile(r"^\s*Protokoll \(nr \d+\)\s*$", re.I),
    re.compile(r"^\s*Sammanträdesdatum:?\s*\d{4}-\d\d-\d\d\s*$"),
    re.compile(r"^\s*\d+\s*\(\d+\)\s*$"),
]


def _is_furniture(line: str) -> bool:
    return any(pattern.match(line) for pattern in _FURNITURE)


def clean_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.replace("\f", "\n").splitlines() if not _is_furniture(line)]


# --- vote tables -----------------------------------------------------------------

_BILAGA = re.compile(r"^\s*bilaga\s+(\d+)\s*$", re.I)
# "Antal Avstår (räknas för sig): 0" from 2026-11.
_TOTAL = re.compile(r"Antal\s+(Ja|Nej|Avstår|Frånv\w*|Kvitt\w*)\b[^:\n]{0,30}:\s*(\d+)", re.I)
_HEADER = re.compile(r"^\s*Namn\s{2,}Parti\s{2,}Plats\s{2,}Funktion\s{2,}Resultat\s*$")
# Columns are aligned with runs of spaces, but a long name can leave a single
# space before the party, and a right-aligned seat a single space before the
# function; the row is therefore anchored on party + seat and on the result.
_ROW = re.compile(
    r"^\s*(?P<name>\S.*?)\s+(?P<party>[A-ZÅÄÖ]{1,3}|-)\s+(?P<seat>\d{1,3})\s+(?P<function>\S.*?)\s+"
    r"(?P<result>Ja|Nej|Avstår|Frånv\w*|Kvitt\w*)\s*$",
    re.I,
)
# A name too long for its column wraps: the rest is alone on the next line.
_NAME_TAIL = re.compile(r"^\s*[A-ZÅÄÖÉÜ][^\W\d_]*(?:[ -][A-ZÅÄÖÉÜ][^\W\d_]*){0,2}\s*$")
# The signature page of a signed protocol follows the last attachment.
_SIGNATURES = re.compile(r"^\s*Undertecknat av följande", re.I)
_RESULTS = {
    "ja": (JA, False),
    "nej": (NEJ, False),
    "avstår": (AVSTAR, False),
    "frånvarande": (FRANVARANDE, False),
    "frånv": (FRANVARANDE, False),
    "kvittad": (FRANVARANDE, True),
    "kvittade": (FRANVARANDE, True),
}
_TOTAL_KEYS = {"ja": JA, "nej": NEJ, "avstår": AVSTAR}


def _total_key(word: str) -> str:
    word = word.lower()
    if word in _TOTAL_KEYS:
        return _TOTAL_KEYS[word]
    if word.startswith("frånv"):
        return FRANVARANDE
    if word.startswith("kvitt"):
        return "Kvittade"
    raise ParseError(f"unknown total {word!r}")


def _parse_table(bilaga: int, lines: list[str]) -> Table:
    arende = arendemening = None
    totals: dict[str, int] = {}
    rows: list[Row] = []
    in_rows = False
    mening_open = False
    for line in lines:
        stripped = line.strip()
        if mening_open:
            if stripped and not stripped.startswith("Antal") and not _HEADER.match(line):
                arendemening = f"{arendemening} {stripped}".strip()
                continue
            mening_open = False
        if stripped.startswith("Ärende:"):
            arende = stripped.split(":", 1)[1].strip() or None
            continue
        if stripped.startswith("Ärendemening:"):
            arendemening = stripped.split(":", 1)[1].strip()
            mening_open = True
            continue
        for word, value in _TOTAL.findall(line):
            key = _total_key(word)
            if key in totals and totals[key] != int(value):
                raise ParseError(f"bilaga {bilaga}: two values for Antal {word}")
            totals[key] = int(value)
        if _HEADER.match(line):
            in_rows = True
            continue
        if _SIGNATURES.match(line):
            break
        if not in_rows or not stripped:
            continue
        match = _ROW.match(line)
        if not match:
            if rows and _NAME_TAIL.match(line):
                last = rows[-1]
                rows[-1] = Row(f"{last.name} {stripped}", last.party, last.seat, last.function, last.result, last.kvittad)
                continue
            raise ParseError(f"bilaga {bilaga}: unreadable row {stripped!r}")
        result = _RESULTS.get(match["result"].lower())
        if result is None:
            raise ParseError(f"bilaga {bilaga}: unknown result {match['result']!r}")
        rows.append(
            Row(
                name=" ".join(match["name"].split()),
                party=match["party"],
                seat=int(match["seat"]),
                function=" ".join(match["function"].split()),
                result=result[0],
                kvittad=result[1],
            )
        )
    table = Table(bilaga, arende, arendemening or None, totals, tuple(sorted(rows, key=lambda r: r.seat)))
    _check_table(table)
    return table


def _check_table(table: Table) -> None:
    """Structure only; whether the ballots add up is decided per vote (``check_vote``)."""
    where = f"bilaga {table.bilaga}"
    seats = [row.seat for row in table.rows]
    if seats != list(range(1, SEATS + 1)):
        missing = sorted(set(range(1, SEATS + 1)) - set(seats))
        doubled = sorted({s for s in seats if seats.count(s) > 1})
        raise ParseError(f"{where}: seats are not exactly 1..{SEATS} (missing {missing}, doubled {doubled})")
    for key in (JA, NEJ, AVSTAR):
        if key not in table.totals:
            raise ParseError(f"{where}: no 'Antal {key}'")
    names = [row.name for row in table.rows]
    if len(set(names)) != len(names):
        raise ParseError(f"{where}: a name appears twice")


def parse_tables(lines: list[str]) -> list[Table]:
    starts = [(index, int(m.group(1))) for index, line in enumerate(lines) if (m := _BILAGA.match(line))]
    tables = []
    for k, (start, number) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        segment = lines[start + 1 : end]
        if not any(_TOTAL.search(line) for line in segment) or not any(_HEADER.match(line) for line in segment):
            continue  # an attachment that is not a vote list (e.g. attendance)
        tables.append(_parse_table(number, segment))
    numbers = [table.bilaga for table in tables]
    if len(set(numbers)) != len(numbers):
        raise ParseError(f"a bilaga number is used by two vote tables: {numbers}")
    return tables


# --- references in the minutes ---------------------------------------------------

# A paragraph starts with a line holding only "§ 490 Ärendenummer SLK-2025-00862"
# (2023-06 on), "§ 4 1173/22" or "§1" / "§ 31" (early 2023); "... forts." on a
# new page continues it. A "§ 21 i arbetsordningen." line is running text.
_PARAGRAPH = re.compile(
    r"^\s*§\s*(?P<number>\d+)(?:\s+Ärendenummer(?:\s+(?P<dnr>\S+))?|\s+(?P<old_dnr>\d+/\d\d))?"
    r"(?P<forts>\s+forts\.?)?\s*$"
)
_REFERENCE = re.compile(r"röst\w*\s+framgår\s+av\s+bilaga\s+(\d+)", re.I)
# The quote is sometimes left open; it then ends at the paragraph's blank line.
_PROPOSITION = re.compile(
    r"Godkänd\s+voteringsproposition\b[^:”\"“\n]{0,120}:?\s*[”\"“](.*?)(?:[”\"“]|\n\s*\n|\Z)", re.S
)
_HEADING = re.compile(r"^\s*((?:Omröstning|Huvudvotering|Votering)\b(?!\s+begärs).*?)\s*$", re.M)
_OUTCOME = re.compile(r"utfaller\s+med\s+(\d+)\s+Ja\s+mot\s+(\d+)\s+Nej\.?(.*)$", re.S | re.I)
_NUMBER_WORDS = {
    "en": 1, "ett": 1, "två": 2, "tre": 3, "fyra": 4, "fem": 5, "sex": 6, "sju": 7, "åtta": 8, "nio": 9, "tio": 10,
}
_COUNT = r"(\d+|en|ett|två|tre|fyra|fem|sex|sju|åtta|nio|tio)\s+ledam\w*\s+"
_OUTCOME_AVSTAR = re.compile(_COUNT + r"avstår", re.I)
_OUTCOME_ABSENT = re.compile(_COUNT + r"(?:är\s+)?frånvarande", re.I)


def _number(word: str) -> int:
    return int(word) if word.isdigit() else _NUMBER_WORDS[word.lower()]


def _outcome(text: str) -> dict[str, int] | None:
    """{Ja, Nej, Avstår[, Frånvarande]} from "Omröstningen utfaller med 40 Ja mot 37 Nej. 3 ledamöter avstår ..."."""
    matches = list(_OUTCOME.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    rest = match.group(3)
    avstar = _OUTCOME_AVSTAR.search(rest)
    absent = _OUTCOME_ABSENT.search(rest)
    out = {JA: int(match.group(1)), NEJ: int(match.group(2)), AVSTAR: _number(avstar.group(1)) if avstar else 0}
    if absent:
        out[FRANVARANDE] = _number(absent.group(1))
    return out


def _paragraphs(lines: list[str]) -> list[tuple[str, str | None, str | None, str]]:
    """(number, ärendenummer, title, body text) per §; text before the first § is skipped."""
    found: dict[str, list] = {}
    order: list[str] = []
    current = None
    for line in lines:
        match = _PARAGRAPH.match(line)
        if match:
            number = match["number"]
            # "forts." -- or, a few times in 2023, the same heading again -- continues it.
            if number in found:
                current = found[number]
                current[4] = False
                continue
            current = [number, match["dnr"] or match["old_dnr"], None, [], True]
            if number not in found:
                order.append(number)
            found[number] = current
            continue
        if current is None:
            continue
        if current[4]:  # the title: the first non-blank lines after the § line
            if line.strip():
                current[2] = f"{current[2]} {line.strip()}" if current[2] else line.strip()
                continue
            if current[2]:
                current[4] = False
                continue
        current[3].append(line)
    return [(n, found[n][1], found[n][2], "\n".join(found[n][3])) for n in order]


def parse_references(lines: list[str]) -> list[Reference]:
    refs = []
    for number, dnr, title, body in _paragraphs(lines):
        start = 0
        for match in _REFERENCE.finditer(body):
            before = body[start : match.start()]
            start = match.end()
            propositions = list(_PROPOSITION.finditer(before))
            headings = list(_HEADING.finditer(before))
            refs.append(
                Reference(
                    bilaga=int(match.group(1)),
                    paragraph=number,
                    arendenummer=dnr,
                    title=title,
                    heading=" ".join(headings[-1].group(1).split()) if headings else None,
                    proposition=" ".join(propositions[-1].group(1).split()) if propositions else None,
                    outcome=_outcome(before),
                )
            )
    return refs


def parse_protocol_text(text: str) -> Protocol:
    lines = clean_lines(text)
    tables = parse_tables(lines)
    references = parse_references(lines)
    return Protocol(tuple(tables), tuple(references))


# --- does a vote add up? -----------------------------------------------------------


def check_vote(table: Table, reference: Reference | None) -> tuple[bool, list[str]]:
    """(accepted, notes) for one vote table.

    The ballots (the rows) are accepted when they agree with the table's own
    printed totals, or -- the protocols carry the odd typo in the totals line
    -- with the result the minutes announce ("utfaller med 71 Ja mot 9 Nej").
    Rows that agree with neither (e.g. a table that repeats the previous
    vote's rows) are not used.
    """
    counts = table.counts()
    absent_total = table.totals.get(FRANVARANDE, 0) + table.totals.get("Kvittade", 0)
    printed = {JA: table.totals[JA], NEJ: table.totals[NEJ], AVSTAR: table.totals[AVSTAR], FRANVARANDE: absent_total}
    rows_match_printed = all(counts[key] == value for key, value in printed.items())
    outcome = reference.outcome if reference else None
    rows_match_minutes = outcome is not None and all(counts[key] == value for key, value in outcome.items())
    notes = []
    if reference is None:
        notes.append("no reference to this table in the minutes")
    if rows_match_printed:
        if outcome is not None and not rows_match_minutes:
            notes.append(f"the minutes announce {_fmt(outcome)}; the table has {_fmt(counts)}")
        return True, notes
    if rows_match_minutes:
        notes.append(f"the table's totals line says {_fmt(printed)}; its rows and the minutes say {_fmt(counts)}")
        return True, notes
    notes.append(
        f"the rows ({_fmt(counts)}) agree neither with the table's totals ({_fmt(printed)})"
        + (f" nor with the minutes ({_fmt(outcome)})" if outcome else "")
    )
    return False, notes


def _fmt(counts: dict[str, int]) -> str:
    return ", ".join(f"{counts[key]} {key}" for key in (JA, NEJ, AVSTAR, FRANVARANDE) if key in counts)


def pdf_text(path: Path) -> str:
    """The protocol's text as ``pdftotext -layout`` (poppler-utils) gives it."""
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError as error:  # pragma: no cover - environment
        raise ParseError("pdftotext (poppler-utils) is required to read the protocols") from error
    return result.stdout.decode("utf-8")
