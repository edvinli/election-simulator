"""Build the Göteborg kommunfullmäktige roll-call outputs.

    uv run python -m scripts.kf_votes.build --update --site-dir /tmp/site
    uv run python -m scripts.kf_votes.build --offline

Reads every protocol in the manifest (downloading what the cache lacks),
parses its vote tables (``parse.py``) and writes, under
``data/processed/kf_votes/``, the same files as the riksdag pipeline, in the
same schema, so the same analysis and the same web page serve both:

* ``<YYYY-ZZ>/votes.json`` and ``<YYYY-ZZ>/summary.json`` per session
  (15 October to 14 October; "2025/26" is 2025-10-15 .. 2026-10-14);
* ``term-<YYYY-ZZ>/summary.json`` per term (four sessions from the
  15 October after an election);
* ``manifest.json`` -- URL, size, SHA-256 and retrieval time of each protocol.

Every session and term is rebuilt on every run (the whole record is a few
hundred votes). As in the riksdag pipeline, a file whose content is unchanged
apart from its provenance is left untouched.

How a protocol becomes votes: each vote table (``Bilaga N``) is one vote;
its id is ``<meeting date>-b<N>``. The minutes' paragraph that refers to the
table gives its title (the item's heading), its number (``§ 490``) and the
approved proposition, which says what Ja and Nej meant. A table whose rows
add up to neither its printed totals nor the result the minutes announce is
left out and listed in ``votes.json`` ``excluded_votes``.
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Sequence

from scripts.riksdag_votes.build import term_context, write_json
from scripts.riksdag_votes.constants import CAVEAT_MAP, ROLE_INDEX
from scripts.riksdag_votes.ingest import Ballot, SessionData, Vote
from scripts.riksdag_votes.site import build_site, _dumps, _write_if_different
from scripts.riksdag_votes.summarize import RULES as RIKSDAG_RULES
from scripts.riksdag_votes.summarize import build_summary, build_votes_payload

from .constants import (
    BODY,
    DEFAULT_CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    ELECTION_YEARS,
    EXIT_PORTAL_UNREACHABLE,
    MANIFEST_FILENAME,
    MOTFORSLAG_HEADING,
    PROCEDURAL_PROPOSITION,
    PROCESSED_DIR_RELATIVE,
    REPO_ROOT,
    SEATS,
    TERM_START_MONTH_DAY,
)
from .fetch import PortalUnreachable, ProtocolStore, all_years, years_to_update
from .parse import ParseError, Protocol, check_vote, parse_protocol_text, pdf_text

LOGGER = logging.getLogger("scripts.kf_votes.build")
INDEX_FILENAME = "index.json"

AVSER_SAK = "sakfrågan"
AVSER_PROCEDUR = "procedur"
VOTERING_HUVUD = "huvud"
VOTERING_MOTFORSLAG = "motförslag"

RULES = dict(
    RIKSDAG_RULES,
    body=BODY,
    seats=SEATS,
    analysis_set=(
        "main votes (votering 'huvud') on the matter itself (avser 'sakfrågan'). Not in it: the vote that picks "
        "the counter-proposal in a main vote (heading mentions 'motförslag'; votering 'motförslag') and "
        f"procedural votes (avser 'procedur': the approved proposition matches /{PROCEDURAL_PROPOSITION.pattern}/i "
        "-- deciding the matter today rather than sending it back or postponing it, whether a question or "
        "interpellation may be put)"
    ),
    source=(
        "the vote tables (Bilaga N) of the protocols published on goteborg.se (Nämndhandlingar); a table is used "
        "if its rows add up to its printed totals or to the result the minutes announce"
    ),
    sessions="15 October .. 14 October; a term is the four sessions from the 15 October after an election",
)
CAVEATS = {
    "kvittning": (
        "Kvittning: a member who pairs off with one of the other side is recorded as absent (until 2026 the "
        "protocols count it separately; it is shown as Frånvarande)."
    ),
    "procedur": "Procedural votes and the votes picking a counter-proposal are in the vote browser but not in the analysis.",
    "map": CAVEAT_MAP,
}


def code_commit() -> dict:
    """The code that built the outputs: HEAD, and whether either pipeline's code had local changes."""

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    status = git("status", "--porcelain", "--", "scripts/kf_votes", "scripts/riksdag_votes")
    return {"code_commit": git("rev-parse", "HEAD"), "code_dirty": bool(status) if status is not None else None}


def session_start_year(day: date) -> int:
    return day.year if day >= date(day.year, *TERM_START_MONTH_DAY) else day.year - 1


def session_label(start_year: int) -> str:
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def term_label(session: str) -> str:
    start = int(session[:4])
    first = max(year for year in ELECTION_YEARS if year <= start)
    return f"{first}-{(first + 4) % 100:02d}"


def term_sessions(label: str) -> tuple[str, ...]:
    first = int(label[:4])
    return tuple(session_label(year) for year in range(first, first + 4))


def person_id(name: str) -> str:
    """A stable id from the name as the protocols print it: 'Aslan Akbas' -> 'aslan-akbas'."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


@dataclass
class Meeting:
    date: str
    url: str
    filename: str
    sha256: str
    record: dict = field(default_factory=dict)
    votes: list[Vote] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def meeting_votes(day: str, protocol: Protocol, record: dict) -> Meeting:
    meeting = Meeting(day, record["url"], record["filename"], record["sha256"], dict(record))
    rm = session_label(session_start_year(date.fromisoformat(day)))
    referenced = {ref.bilaga for ref in protocol.references}
    tables = {table.bilaga for table in protocol.tables}
    for bilaga in sorted(referenced - tables):
        meeting.notes.append(f"{day}: the minutes refer to bilaga {bilaga}, which has no vote table")
    for table in protocol.tables:
        vote_id = f"{day}-b{table.bilaga}"
        reference = protocol.reference(table.bilaga)
        accepted, notes = check_vote(table, reference)
        meeting.notes.extend(f"{vote_id}: {note}" for note in notes)
        if not accepted:
            meeting.excluded.append({"id": vote_id, "date": day, "bilaga": table.bilaga, "reason": "; ".join(notes)})
            continue
        heading = reference.heading if reference else None
        proposition = reference.proposition if reference else None
        ballots = tuple(
            Ballot(
                banknummer=row.seat,
                intressent_id=person_id(row.name),
                rost=row.result,
                parti=row.party,
                valkrets=None,
                namn=row.name,
                fornamn=None,
                efternamn=None,
                kon=None,
                fodd=None,
                iort=None,
            )
            for row in table.rows
        )
        if len({b.intressent_id for b in ballots}) != len(ballots):
            raise ParseError(f"{vote_id}: two members share an id")
        paragraph = reference.paragraph if reference and reference.paragraph else ""
        meeting.votes.append(
            Vote(
                votering_id=vote_id,
                rm=rm,
                beteckning=f"§ {paragraph}" if paragraph else f"Bilaga {table.bilaga}",
                punkt=str(table.bilaga),
                avser=AVSER_PROCEDUR if proposition and PROCEDURAL_PROPOSITION.search(proposition) else AVSER_SAK,
                votering=VOTERING_MOTFORSLAG if heading and MOTFORSLAG_HEADING.search(heading) else VOTERING_HUVUD,
                hangar_id=paragraph,
                date=day,
                date_source="protocol",
                committee=None,
                committee_kind="none",
                source="protocol",
                ballots=ballots,
                title=(reference.title if reference else None) or table.arendemening,
                punkt_title=proposition,
                dok_id=None,
            )
        )
    return meeting


def load_meetings(store: ProtocolStore) -> list[Meeting]:
    meetings = []
    for day, record in sorted(store.protocols.items()):
        try:
            protocol = parse_protocol_text(pdf_text(store.path(day)))
        except ParseError as error:
            raise ParseError(f"{day} ({record['filename']}): {error}") from error
        meetings.append(meeting_votes(day, protocol, record))
    return meetings


def _documents(meetings: Sequence[Meeting]) -> dict:
    return {m.date: {"url": m.url, "filename": m.filename, "sha256": m.sha256} for m in meetings}


def votes_payload(session: SessionData, meetings: Sequence[Meeting], provenance: dict) -> dict:
    payload = build_votes_payload(session, provenance)
    documents = _documents(meetings)
    for vote in payload["votes"]:
        vote["document_url"] = documents[vote["date"]]["url"]
    payload["seats"] = SEATS
    payload["body"] = BODY
    payload["meetings"] = documents
    payload["encoding"].update(
        {
            "ballots": f"{SEATS} characters, character b-1 = ballot of seat b: J=Ja, N=Nej, A=Avstår, F=Frånvarande",
            "rosters": f"{SEATS} seat_holders indices, element b-1 = occupant of seat b (member or substitute)",
            "title": "heading of the protocol paragraph (§) the vote belongs to",
            "punkt_title": "the approved proposition: what Ja and what Nej meant",
            "beteckning": "the protocol paragraph, '§ 490'",
            "punkt": "number of the protocol attachment (bilaga) with the vote table",
            "document_url": "the protocol (PDF) on goteborg.se",
            "dok_id": "always null (no riksdag document)",
        }
    )
    return payload


def build(store: ProtocolStore, output_dir: Path, *, generated_at_utc: str, code: dict, today: date) -> dict[str, int]:
    meetings = load_meetings(store)
    sessions: dict[str, SessionData] = {}
    session_meetings: dict[str, list[Meeting]] = {}
    for meeting in meetings:
        rm = session_label(session_start_year(date.fromisoformat(meeting.date)))
        session = sessions.setdefault(rm, SessionData(rm=rm, votes=[]))
        session.votes.extend(meeting.votes)
        session.excluded.extend(meeting.excluded)
        session.notes.extend(meeting.notes)
        session.source_files.add(meeting.date)
        session_meetings.setdefault(rm, []).append(meeting)

    def provenance(rms: Sequence[str]) -> dict:
        sources = [
            {
                "meeting": m.date,
                "file": m.filename,
                "url": m.url,
                "sha256": m.sha256,
                "bytes": m.record.get("bytes"),
                "retrieved_at_utc": m.record.get("retrieved_at_utc"),
            }
            for rm in rms
            for m in session_meetings.get(rm, [])
        ]
        return dict(code, generated_at_utc=generated_at_utc, sources=sources)

    def notes_of(rms: Sequence[str]) -> list[str]:
        out = []
        for rm in rms:
            session = sessions[rm]
            out.extend(session.notes)
            if session.excluded:
                out.append(f"{rm}: {len(session.excluded)} vote table(s) excluded; see votes.json excluded_votes")
        return out

    written: dict[str, int] = {}
    contexts: dict[str, dict] = {}
    for label in sorted({term_label(rm) for rm in sessions}):
        rms = [rm for rm in term_sessions(label) if rm in sessions]
        votes = [vote for rm in rms for vote in sessions[rm].votes]
        all_begun = date.fromisoformat(f"{term_sessions(label)[-1][:4]}-10-15") <= today
        summary = build_summary(
            votes,
            scope={"kind": "term", "label": label, "sessions": rms, "term_complete": all_begun},
            provenance=provenance(rms),
            notes=notes_of(rms),
            blocs=None,
            extra={"rules": RULES, "caveats": CAVEATS, "body": BODY},
        )
        path = output_dir / f"term-{label}" / "summary.json"
        written[str(path)] = write_json(path, summary)
        contexts[label] = term_context(label, summary)

    for rm, session in sorted(sessions.items()):
        slug = rm.replace("/", "-")
        prov = provenance([rm])
        path = output_dir / slug / "votes.json"
        written[str(path)] = write_json(path, votes_payload(session, session_meetings[rm], prov))
        context = contexts.get(term_label(rm)) or {}
        summary = build_summary(
            session.votes,
            scope={"kind": "session", "label": rm, "sessions": [rm]},
            provenance=prov,
            notes=notes_of([rm]),
            blocs=None,
            map_reference=context.get("map_reference"),
            extra={"rules": RULES, "caveats": CAVEATS, "body": BODY},
        )
        path = output_dir / slug / "summary.json"
        written[str(path)] = write_json(path, summary)
    return written


def export_site(output_dir: Path, site_dir: Path) -> dict[str, int]:
    """The riksdag site layout (``scripts.riksdag_votes.site``) for these outputs."""
    files, index = build_site(output_dir)
    index["source"] = {"repository": "edvinli/election-simulator", "path": PROCESSED_DIR_RELATIVE}
    index["body"] = BODY
    assert index["role"] == ROLE_INDEX
    site_dir = Path(site_dir)
    written = {}
    for relative, data in sorted(files.items()):
        path = site_dir / relative
        written[str(path)] = _write_if_different(path, data)
    path = site_dir / INDEX_FILENAME
    written[str(path)] = _write_if_different(path, _dumps(index).encode("utf-8"))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--site-dir", type=Path, help="also write the website layout (index.json + copies) here")
    network = parser.add_mutually_exclusive_group()
    network.add_argument(
        "--update", action="store_true", help="look for new protocols (this year's meetings; last year's in January)"
    )
    network.add_argument("--crawl-all", action="store_true", help="look for protocols of every meeting since 2023")
    network.add_argument("--offline", action="store_true", help="use only cached protocols attested by the manifest")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    now = datetime.now(timezone.utc).replace(microsecond=0)
    store = ProtocolStore(args.cache_dir, args.output_dir / MANIFEST_FILENAME)
    unreachable = None
    if args.update or args.crawl_all:
        years = all_years(now.date()) if args.crawl_all else years_to_update(now.date())
        try:
            changed = store.update(years, revisit_days=45, today=now.date())
        except PortalUnreachable as error:
            # The portal is down, not changed: rebuild from the cached
            # protocols (any downloaded before the failure are kept) and say so
            # in the exit status. A protocol missing from the cache still fails.
            unreachable = str(error)
            LOGGER.warning("portal unreachable, building from the cached protocols: %s", error)
            print("protocols added or replaced: not checked, the portal was unreachable")
        else:
            print(f"protocols added or replaced: {' '.join(changed) or 'none'}")
    store.ensure_cached(offline=args.offline)
    store.write_manifest()
    written = build(
        store,
        args.output_dir,
        generated_at_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        code=code_commit(),
        today=now.date(),
    )
    written[str(store.manifest_path)] = store.manifest_path.stat().st_size
    if args.site_dir is not None:
        written.update(export_site(args.output_dir, args.site_dir))
    for path, size in sorted(written.items()):
        print(f"{size:>10}  {path}")
    if unreachable is not None:
        print(f"portal unreachable: {unreachable}", file=sys.stderr)
        return EXIT_PORTAL_UNREACHABLE
    return 0


if __name__ == "__main__":
    sys.exit(main())
