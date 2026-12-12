"""Named constants for the Göteborg kommunfullmäktige roll-call pipeline.

The analysis itself (party lines, agreement, the map, votes against the
line) is the riksdag pipeline's (``scripts.riksdag_votes``) and uses its
thresholds; this module holds what is particular to Göteborg: where the
protocols are, how many seats, how sessions and terms are cut, and which
votes are procedural.
"""

from __future__ import annotations

import re
from pathlib import Path

from scripts.riksdag_votes.constants import AVSTAR, FRANVARANDE, JA, NEJ  # noqa: F401 (re-exported)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "raw" / "kf_votes"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "kf_votes"
PROCESSED_DIR_RELATIVE = "data/processed/kf_votes"
WEBSITE_DIR_RELATIVE = "files/goteborg-kf"
DATA_BRANCH = "data/kf-votes"
WEBSITE_BRANCH = "master"
MANIFEST_FILENAME = "manifest.json"
ROLE_MANIFEST = "kf_votes_source_manifest"
BODY = "Göteborgs kommunfullmäktige"

# --- Sources -------------------------------------------------------------------
# The city's "Nämndhandlingar" portal: a form (nämnd + år) lists the meetings
# of a year; each meeting page links its documents on www4.goteborg.se. The
# portal's URLs carry session state, so a crawl starts at the landing page and
# follows the form's own action and links, with cookies.
PORTAL_URL = "https://goteborg.se/wps/portal/start/kommun-och-politik/handlingar-och-protokoll/namndhandlingar/valj-namnd-och-ar/"
PORTAL_NAMND = "Kommunfullmäktige"
# The portal lists meetings from 2023; earlier protocols are not published there.
FIRST_YEAR = 2023
DOCUMENT_HOST = "https://www4.goteborg.se/"
# The protocol is the document whose file name starts with "KF_protokoll"
# (KF_protokoll_20251127.pdf, KF_Protokoll_20230608.pdf,
# KF_protokoll_20261029.signerad.pub.pdf, KF_protokoll_261112_signerad.pub.pdf);
# snabbprotokoll, yttrandeprotokoll, protokollsutdrag and the protocols of
# immediate adjustment ("omedelbar justering", "OJ") are other documents.
PROTOCOL_FILENAME = re.compile(r"^kf_?protokoll[_ ]", re.I)
# One request: no answer within HTTP_TIMEOUT_SECONDS is a failed attempt. A
# connection failure, a timeout, HTTP 5xx or 429 is retried after each of
# HTTP_RETRY_WAITS_SECONDS in turn, so one request rides out about 20
# minutes of portal outage (goteborg.se was unreachable for ~10 minutes
# around 23:20 UTC on 2026-12-11).
HTTP_TIMEOUT_SECONDS = 30
HTTP_RETRY_WAITS_SECONDS = (60.0, 300.0, 900.0)
HTTP_ATTEMPTS = len(HTTP_RETRY_WAITS_SECONDS) + 1
# The build exits with this status (EX_TEMPFAIL) when the portal could not
# be reached but the outputs were rebuilt from the cached protocols.
EXIT_PORTAL_UNREACHABLE = 75
HTTP_MIN_INTERVAL_SECONDS = 1.0
USER_AGENT = "kf-votes-pipeline/1.0 (+https://github.com/edvinli/election-simulator)"

# --- Chamber ---------------------------------------------------------------------
SEATS = 81
# Display order, left to right, as the riksdag page: V S MP C L KD M SD, with
# Demokraterna (D), a local party, next to M.
PARTY_ORDER = ("V", "S", "MP", "C", "L", "KD", "M", "D", "SD")

# --- Sessions and terms ------------------------------------------------------------
# A municipal term starts on 15 October of the election year. Sessions are cut
# the same way ("2025/26" = 2025-10-15 .. 2026-10-14), so a term is exactly
# four sessions, as in the riksdag pipeline.
TERM_START_MONTH_DAY = (10, 15)
ELECTION_YEARS = (2022, 2026, 2030, 2034)

# --- Vote selection ----------------------------------------------------------------
# The analysis set (agreement, map, votes against the line) is the riksdag
# pipeline's ``votering == 'huvud' and avser == 'sakfrågan'``:
#   * votering: "motförslag" for the vote that picks the counter-proposal in a
#     main vote (heading mentions "motförslag"), else "huvud";
#   * avser: "procedur" when the proposition is about procedure -- deciding
#     the matter today rather than sending it back or postponing it
#     ("ärendets avgörande idag"), återremiss, bordläggning, or whether an
#     interpellation or question may be put -- else "sakfrågan".
# Every vote stays in the vote browser.
MOTFORSLAG_HEADING = re.compile(r"motförslag", re.I)
PROCEDURAL_PROPOSITION = re.compile(
    r"avgörande\s+idag|återremi|bordlägg|interpellation|frågan\s+från|får\s+ställas|ska\s+få\s+ställas",
    re.I,
)
