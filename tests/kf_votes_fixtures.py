"""Synthetic kommunfullmäktige protocol text in the two layouts pdftotext gives.

``old_table`` is the layout up to 2026-09 (totals on one line, column header
once, ``Bilaga N``); ``new_table`` the signed protocols from 2026-10 (one
total per line, ``Antal Avstår (räknas för sig)``, header repeated on every
page, ``BILAGA N``, a signature page at the end). Page furniture -- running
header, page number, "Protokoll nr" -- is put inside the tables as in the
real files.
"""

from __future__ import annotations

FIRST = ["Anna", "Bo", "Cecilia", "David", "Eva", "Filip", "Greta", "Hassan", "Ida"]
LAST = ["Ahl", "Berg", "Ceder", "Dahl", "Ek", "Fors", "Gran", "Hed", "Ström"]
# 81 seats: S 1-20, M 21-35, V 36-46, D 47-55, SD 56-63, MP 64-69, L 70-74, KD 75-78, C 79-81.
SEAT_PARTIES = (
    ["S"] * 20 + ["M"] * 15 + ["V"] * 11 + ["D"] * 9 + ["SD"] * 8 + ["MP"] * 6 + ["L"] * 5 + ["KD"] * 4 + ["C"] * 3
)
FUNCTIONS = {1: "Ordförande", 2: "1:e vice ordförande", 3: "2:e v Ordf"}


def names() -> list[str]:
    return [f"{first} {last}" for last in LAST for first in FIRST]


def rows(results: dict[int, str] | None = None, *, wrap_seat: int | None = None) -> list[tuple]:
    """(name, party, seat, function, result) per seat; default S/V/MP Ja, others Nej."""
    out = []
    for seat, (name, party) in enumerate(zip(names(), SEAT_PARTIES), start=1):
        result = (results or {}).get(seat) or ("Ja" if party in ("S", "V", "MP") else "Nej")
        function = FUNCTIONS.get(seat, "Ersättare" if seat == 80 else "Ledamot")
        if seat == wrap_seat:
            name = name + " Långnamnsson"
        out.append((name, party, seat, function, result))
    return out


def tally(table_rows: list[tuple]) -> dict[str, int]:
    out = {"Ja": 0, "Nej": 0, "Avstår": 0, "Frånvarande": 0}
    for row in table_rows:
        out["Frånvarande" if row[4].startswith(("Frånv", "Kvitt")) else row[4]] += 1
    return out


def _row_line(row: tuple, wrap: bool = False) -> list[str]:
    name, party, seat, function, result = row
    if wrap:
        first, rest = name.rsplit(" ", 1)
        return [f"{first:<35}{party:<19}{seat:<8}{function:<24}{result}", rest]
    return [f"{name:<35}{party:<19}{seat:<8}{function:<24}{result}"]


FURNITURE = [
    "",
    "Göteborgs Stad Kommunfullmäktige protokoll                                          81 (98)",
    "Kommunfullmäktige",
    "                                                                        Protokoll nr 11",
    "                                                        Sammanträdesdatum: 2025-11-27",
    "",
]
HEADER = "Namn                               Parti              Plats   Funktion           Resultat"


def old_table(bilaga: int, table_rows: list[tuple], *, totals: dict[str, int] | None = None, arende: int = 7,
              mening: str = "Göteborgs Stads delårsrapport per augusti 2025", wrap_seat: int | None = None) -> str:
    t = totals or tally(table_rows)
    lines = [
        f"Bilaga {bilaga}",
        "",
        "",
        f"Ärende: {arende}",
        "",
        f"Ärendemening: {mening}",
        "",
        f"Antal Ja: {t['Ja']}        Antal Nej: {t['Nej']}           Antal Avstår: {t['Avstår']}      "
        f"Antal Frånv: {t['Frånvarande']}         Antal Kvittade: 0",
        "",
        HEADER,
    ]
    for index, row in enumerate(table_rows):
        if index == 40:
            lines += FURNITURE
        lines += _row_line(row, wrap=row[2] == wrap_seat)
    return "\n".join(lines + FURNITURE)


def new_table(bilaga: int, table_rows: list[tuple], *, arende: int = 7,
              mening: str = "Göteborgs Stads delårsrapport per augusti 2026") -> str:
    t = tally(table_rows)
    lines = [
        "                                                                 Sammanträdesdatum: 2026-11-26",
        f"BILAGA {bilaga}",
        f"Ärende: {arende}",
        f"Ärendemening: {mening}",
        "",
        "",
        f"Antal Ja: {t['Ja']}",
        f"Antal Nej: {t['Nej']}",
        f"Antal Avstår (räknas för sig): {t['Avstår']}",
    ]
    if t["Frånvarande"]:
        lines.append(f"Antal Frånvarande: {t['Frånvarande']}")
    lines.append(HEADER)
    for index, row in enumerate(table_rows):
        if index in (30, 60):
            lines += ["\f", "Göteborgs Stad Kommunfullmäktige, protokoll                                          18 (21)", HEADER]
        lines += _row_line(row)
    return "\n".join(lines)


SIGNATURES = "\n".join(
    ["\f", "Göteborgs Stad Kommunfullmäktige, protokoll                                          21 (21)",
     "Undertecknat av följande personer", "", "", "ASLAN AKBAS", "Ordförande"]
)


def outcome_sentence(t: dict[str, int], bilaga: int) -> str:
    text = f"Omröstningen utfaller med {t['Ja']} Ja mot {t['Nej']} Nej."
    if t["Avstår"]:
        text += f" {t['Avstår']} ledamöter avstår från att rösta."
    if t["Frånvarande"]:
        text += "\n1 ledamot är frånvarande." if t["Frånvarande"] == 1 else f"\n{t['Frånvarande']} ledamöter är frånvarande."
    return text + f" Hur var och en röstar framgår av bilaga {bilaga}."


def paragraph(number: int, title: str, votes: list[tuple[str, str, dict, int]], *, dnr: str = "SLK-2025-00862",
              forts_before: int | None = None) -> str:
    """A § with its votes: (heading, proposition, tally, bilaga) each.
    ``forts_before``: put a page break with "§ N ... forts." before that vote."""
    lines = [f"§ {number} Ärendenummer {dnr}", title, "", "Beslut", "Enligt kommunstyrelsens förslag.", "",
             "Handlingar", "Yrkande från C den 26 november 2025, som framgår av bilaga 1 till handlingen.", ""]
    for index, (heading, proposition, t, bilaga) in enumerate(votes):
        if index == forts_before:
            lines += FURNITURE + [f"§ {number} Ärendenummer {dnr} forts.", ""]
        lines += [
            "Propositionsordning",
            "Ordföranden ställer propositioner på yrkandena och finner att kommunstyrelsens förslag",
            "har bifallits. Omröstning begärs.",
            "",
            heading,
            f"Godkänd voteringsproposition: ”{proposition}”",
            "",
            outcome_sentence(t, bilaga),
            "",
        ]
    return "\n".join(lines)


def protocol(paragraphs: list[str], tables: list[str], *, signed: bool = False) -> str:
    head = "\n".join(["Göteborgs Stad Kommunfullmäktige, protokoll                                          1 (98)",
                      "Protokoll nr 11", "Sammanträdesdatum: 2025-11-27", "", "Närvarande ledamöter", ""])
    body = "\n\f".join([head, *paragraphs, "Bilaga 1\nNärvarolista\n\nNamn    Parti\nAnna Ahl    S", *tables])
    return body + ("\n" + SIGNATURES if signed else "") + "\n"
