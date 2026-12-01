"""Certified results of the 2006-2022 elections in the website's result schema.

The chart draws each election's result as diamonds on its election day. The
website reads ``results/<year>.json`` (schema 1.0, ``official_election_result``),
the format of the committed 2026 result. These files carry the same fields
for the earlier elections:

* votes and shares from ``elections/riksdag_election_results.csv``;
* seats from Valmyndigheten: the committed 2006 national page and 2022
  ``RD_S.json``, and the 2010, 2014 and 2018 seat pages (``valda.html``) of
  historik.val.se, fetched into ``data/raw/early_history/``. Each seat page
  also lists the previous election's seats, which must agree with the
  previous file.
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
from typing import Any

from scripts.simulator.config import PARLIAMENTARY_PARTIES_8
from scripts.simulator.election_cycles import ordinary_election_date

ROOT = Path(__file__).resolve().parents[2]
RAW_ELECTIONS = ROOT / "data" / "raw" / "elections"
RAW_DIR = ROOT / "data" / "raw" / "early_history"
RESULTS_FILE = ROOT / "data" / "processed" / "elections" / "riksdag_election_results.csv"
SEAT_PAGE = "https://historik.val.se/val/val{year}/slutresultat/R/rike/valda.html"
SEAT_PAGE_YEARS = (2010, 2014, 2018)
YEARS = (2006, 2010, 2014, 2018, 2022)
SOURCE_PARTY = {"M": "M", "FP": "L", "L": "L", "C": "C", "KD": "KD", "S": "S", "V": "V", "MP": "MP", "SD": "SD"}


def _tables(text: str) -> list[list[list[str]]]:
    return [
        [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
          for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S | re.I)]
         for r in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S | re.I)]
        for t in re.findall(r"<table[^>]*>(.*?)</table>", text, re.S | re.I)
    ]


def fetch_seat_pages() -> dict[int, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    paths = {}
    for year in SEAT_PAGE_YEARS:
        url = SEAT_PAGE.format(year=year)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
        path = RAW_DIR / f"val{year}_valda.html"
        path.write_bytes(body)
        paths[year] = path
        manifest.append({"election_year": year, "source_url": url, "local_filename": path.name,
                         "sha256": hashlib.sha256(body).hexdigest(), "byte_count": len(body),
                         "retrieved_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat()})
    (RAW_DIR / "seat_pages_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths


def _seat_page(year: int) -> tuple[dict[str, int], dict[str, int]]:
    """This election's and the previous election's national seats."""

    text = (RAW_DIR / f"val{year}_valda.html").read_bytes().decode("iso-8859-1")
    table = next(t for t in _tables(text) if t and t[0][:3] == ["Förk.", "Parti", f"Mandat {year}"])
    current, previous = {}, {}
    for row in table[1:]:
        if row[0] in SOURCE_PARTY:
            current[SOURCE_PARTY[row[0]]] = int(row[2] or 0)
            previous[SOURCE_PARTY[row[0]]] = int(row[4] or 0)
    return current, previous


def _seats_2006() -> dict[str, int]:
    text = (RAW_ELECTIONS / "val2006_roster.html").read_bytes().decode("iso-8859-1")
    table = next(t for t in _tables(text) if t and t[0][:1] == ["Röstfördelning"])
    seats = {SOURCE_PARTY[r[0]]: int(r[4]) for r in table[2:] if r and r[0] in SOURCE_PARTY}
    seats.setdefault("SD", 0)
    return seats


def _seats_2022() -> dict[str, int]:
    payload = json.loads((RAW_ELECTIONS / "val2022_RD_S.json").read_text(encoding="utf-8"))
    return {SOURCE_PARTY[p["partiforkortning"]]: int(p["antalMandat"]) for p in payload["partiMandat"]
            if p["partiforkortning"] in SOURCE_PARTY}


def seats_by_year() -> dict[int, dict[str, int]]:
    seats = {2006: _seats_2006(), 2022: _seats_2022()}
    for year in SEAT_PAGE_YEARS:
        current, previous = _seat_page(year)
        seats[year] = current
        if previous != {p: seats[year - 4].get(p, 0) for p in previous}:
            raise ValueError(f"The {year} seat page disagrees with the {year - 4} seats")
    for year, by_party in seats.items():
        by_party = {p: by_party.get(p, 0) for p in PARLIAMENTARY_PARTIES_8}
        if sum(by_party.values()) != 349:
            raise ValueError(f"{year}: seats sum to {sum(by_party.values())}")
        seats[year] = by_party
    if seats[2022] != {p: seats[2022][p] for p in PARLIAMENTARY_PARTIES_8}:
        raise ValueError("2022 seats are incomplete")
    return seats


def _utc_seconds(value: str) -> str:
    instant = datetime.fromisoformat(value).astimezone(timezone.utc)
    return instant.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_results(output_dir: Path) -> list[Path]:
    rows: dict[int, list[dict[str, str]]] = {}
    with RESULTS_FILE.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.setdefault(int(row["election_year"]), []).append(row)
    sources = {
        entry["election_year"]: entry
        for entry in json.loads((RAW_ELECTIONS / "retrieval_manifest.json").read_text(encoding="utf-8"))["documents"]
        if entry.get("document_type") == "primary"
    }
    seats = seats_by_year()
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for year in YEARS:
        votes = {r["party"]: int(r["votes"]) for r in rows[year]}
        valid = int(rows[year][0]["valid_votes_total"])
        if sum(votes.values()) != valid:
            raise ValueError(f"{year}: party votes do not sum to the valid votes")
        other = sum(v for p, v in votes.items() if p not in PARLIAMENTARY_PARTIES_8)
        source = sources[year]
        raw = RAW_ELECTIONS / source["local_filename"]
        if _sha256(raw) != source["sha256"]:
            raise ValueError(f"{raw.name} does not match its retrieval manifest")
        election = ordinary_election_date(year)
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "role": "official_election_result",
            "election_date": election.isoformat(),
            "next_election_date": ordinary_election_date(year + 4).isoformat(),
            "authority": "Valmyndigheten",
            "certification_status": "FINAL_CERTIFIED",
            "source_url": source["source_url"],
            "seat_source_url": (SEAT_PAGE.format(year=year) if year in SEAT_PAGE_YEARS else source["source_url"]),
            "retrieved_at_utc": _utc_seconds(source["retrieved_at"]),
            "raw_sha256": source["sha256"],
            "vote_share_definition": "national_vote_share",
            "valid_national_votes": valid,
            "total_seats": 349,
            "party_order": list(PARLIAMENTARY_PARTIES_8),
            "parties": {
                p: {"votes": votes[p], "vote_share_pct": round(100 * votes[p] / valid, 4), "seats": seats[year][p]}
                for p in PARLIAMENTARY_PARTIES_8
            },
            "other_parties": {"votes": other, "vote_share_pct": round(100 * other / valid, 4), "seats": 0},
        }
        if election.isoformat() != rows[year][0]["election_date"]:
            raise ValueError(f"{year}: election date {rows[year][0]['election_date']} != {election}")
        path = output_dir / f"{year}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written
