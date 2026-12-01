"""Certified 2006 and 2010 constituency votes: the 2010 and 2014 baselines.

Source: Valmyndigheten's historical result pages (historik.val.se), the same
source as the committed 2014 constituency votes. Each 2010 constituency page
lists the 2010 votes and, beside them, the 2006 votes with SD broken out of
"other parties". The 2006 pages of the same archive are fetched as an
independent check: they agree with the 2010 page's 2006 column party by
party once SD is folded back into "other".

The nine model categories are M, L (FP), C, KD, S, V, MP, SD and REST, where
REST is every other party (FI included), exactly as in the 2014-2026 rows.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from scripts.geography.config import CODE_TO_CONSTITUENCY_NAME, OFFICIAL_CONSTITUENCY_CODES
from scripts.simulator.config import MODEL_PARTIES_9

URL_2010 = "https://historik.val.se/val/val2010/slutresultat/R/rvalkrets/{code}/index.html"
URL_2006 = "https://historik.val.se/val/val2006/slutlig/R/riksdagsvalkrets/{code}/roster.html"
RAW_FILENAME = "val2006_2010_constituencies_votes.json"
PROCESSED_FILENAME = "constituency_party_votes_2006_2010.csv"
SOURCE_PARTY = {"M": "M", "FP": "L", "C": "C", "KD": "KD", "S": "S", "V": "V", "MP": "MP", "SD": "SD", "ÖVR": "REST"}
PROCESSED_FIELDS = (
    "election_year", "constituency_code", "constituency_name", "party", "votes",
    "constituency_valid_votes", "party_share",
)


def _get(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("iso-8859-1")


def _rows(table: str) -> list[list[str]]:
    return [
        [html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
         for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S | re.I)]
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S | re.I)
    ]


def _tables(page: str) -> list[list[list[str]]]:
    return [_rows(t) for t in re.findall(r"<table[^>]*>(.*?)</table>", page, re.S | re.I)]


def _int(value: str) -> int:
    return int(value.replace(" ", "").replace("\xa0", ""))


def parse_2010_page(page: str) -> dict[str, Any]:
    """Both elections' votes from a 2010 constituency page."""

    title = html.unescape(re.search(r"<title>(.*?)</title>", page, re.S).group(1))
    table = next(t for t in _tables(page) if t and t[0][:3] == ["Förk.", "Parti", "Antal2010"])
    votes = {2010: {}, 2006: {}}
    valid = {}
    for row in table[1:]:
        code = row[0]
        if code in SOURCE_PARTY:
            votes[2010][code] = _int(row[2])
            votes[2006][code] = _int(row[6])
        elif row[1] == "Giltiga röster":
            valid = {2010: _int(row[2]), 2006: _int(row[6])}
    return {"name": title.split(" - ")[0].strip(), "votes": votes, "valid_votes": valid}


def parse_2006_page(page: str) -> dict[str, Any]:
    """A 2006 constituency page; SD is not separated from other parties there."""

    tables = _tables(page)
    table = next(t for t in tables if t and t[0][:1] == ["Röstfördelning"])
    votes = {row[0]: _int(row[2]) for row in table[2:] if row and row[0] in SOURCE_PARTY}
    summary = next(t for t in tables if t and t[0][:1] == ["Röstredovisning"])
    valid = next(_int(row[1]) for row in summary if row[0] == "Summa giltiga röster")
    return {"votes": votes, "valid_votes": valid}


def fetch(raw_dir: Path) -> Path:
    """Fetch all 29 constituencies for both elections and store the parsed votes."""

    constituencies: dict[str, Any] = {}
    page_hashes: dict[str, str] = {}
    for code in OFFICIAL_CONSTITUENCY_CODES:
        page_2010 = _get(URL_2010.format(code=code))
        page_2006 = _get(URL_2006.format(code=code))
        page_hashes[URL_2010.format(code=code)] = hashlib.sha256(page_2010.encode("iso-8859-1")).hexdigest()
        page_hashes[URL_2006.format(code=code)] = hashlib.sha256(page_2006.encode("iso-8859-1")).hexdigest()
        parsed = parse_2010_page(page_2010)
        constituencies[code] = {
            "name": parsed["name"],
            "votes_2010": parsed["votes"][2010],
            "valid_votes_2010": parsed["valid_votes"][2010],
            "votes_2006": parsed["votes"][2006],
            "valid_votes_2006": parsed["valid_votes"][2006],
            "check_2006_page": parse_2006_page(page_2006),
        }
    payload = {
        "source": "Valmyndigheten, historik.val.se",
        "url_2010": URL_2010,
        "url_2006": URL_2006,
        "retrieved_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "page_sha256": page_hashes,
        "constituencies": constituencies,
    }
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / RAW_FILENAME
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination


def _national_votes(results_file: Path, year: int) -> dict[str, int]:
    totals: dict[str, int] = {}
    with Path(results_file).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["election_year"]) == year:
                party = row["party"] if row["party"] in MODEL_PARTIES_9 else "REST"
                totals[party] = totals.get(party, 0) + int(row["votes"])
    return totals


def validate(raw: Mapping[str, Any], results_file: Path) -> None:
    """Every check the processed rows rely on; raises on the first failure."""

    constituencies = raw["constituencies"]
    if sorted(constituencies) != list(OFFICIAL_CONSTITUENCY_CODES):
        raise ValueError("Expected exactly the 29 official constituencies")
    for code, entry in constituencies.items():
        if entry["name"] != CODE_TO_CONSTITUENCY_NAME[code]:
            raise ValueError(f"{code}: page names {entry['name']!r}, expected {CODE_TO_CONSTITUENCY_NAME[code]!r}")
        for year in (2006, 2010):
            votes = entry[f"votes_{year}"]
            if set(votes) != set(SOURCE_PARTY):
                raise ValueError(f"{code} {year}: parties {sorted(votes)}")
            if sum(votes.values()) != entry[f"valid_votes_{year}"]:
                raise ValueError(f"{code} {year}: parties do not sum to the valid votes")
        check = entry["check_2006_page"]
        if check["valid_votes"] != entry["valid_votes_2006"]:
            raise ValueError(f"{code}: 2006 valid votes disagree between the two pages")
        for party, value in check["votes"].items():
            expected = entry["votes_2006"][party] + (entry["votes_2006"]["SD"] if party == "ÖVR" else 0)
            if value != expected:
                raise ValueError(f"{code}: 2006 {party} disagrees between the two pages")
    for year in (2006, 2010):
        national = _national_votes(results_file, year)
        summed: dict[str, int] = {}
        for entry in constituencies.values():
            for party, value in entry[f"votes_{year}"].items():
                summed[SOURCE_PARTY[party]] = summed.get(SOURCE_PARTY[party], 0) + value
        if summed != national:
            raise ValueError(f"{year}: constituency votes {summed} do not sum to the national result {national}")


def process(raw_file: Path, results_file: Path, output_dir: Path) -> Path:
    """Validated 9-category rows in the production geography file's schema."""

    raw = json.loads(Path(raw_file).read_text(encoding="utf-8"))
    validate(raw, results_file)
    rows = []
    for year in (2006, 2010):
        for code in OFFICIAL_CONSTITUENCY_CODES:
            entry = raw["constituencies"][code]
            valid = entry[f"valid_votes_{year}"]
            by_party = {SOURCE_PARTY[p]: v for p, v in entry[f"votes_{year}"].items()}
            for party in sorted(MODEL_PARTIES_9):
                rows.append({
                    "election_year": year,
                    "constituency_code": code,
                    "constituency_name": CODE_TO_CONSTITUENCY_NAME[code],
                    "party": party,
                    "votes": by_party[party],
                    "constituency_valid_votes": valid,
                    "party_share": by_party[party] / valid,
                })
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / PROCESSED_FILENAME
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROCESSED_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return destination
