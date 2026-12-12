# Göteborg kommunfullmäktige roll-call votes

`scripts/kf_votes` reads every roll-call vote (*omröstning*) of Göteborgs
kommunfullmäktige (KF) from the published protocols. It writes the same files,
in the same schema, as the riksdag pipeline ([riksdag_votes.md](riksdag_votes.md)).
The party-line, agreement, map and against-the-line analysis is that
pipeline's code with its thresholds, unchanged. The website page
`/goteborg-roster/` draws the files with the riksdag page's script.

```
uv run python -m scripts.kf_votes.build --update --site-dir /tmp/site   # look for new protocols, rebuild
uv run python -m scripts.kf_votes.build --crawl-all                     # every meeting since 2023
uv run python -m scripts.kf_votes.build --offline                       # cached protocols only
```

`pdftotext` (poppler-utils) must be installed.

## Sources

The city's *Nämndhandlingar* portal lists KF's meetings by year
(`fetch.py`). Each meeting page links the meeting's documents. The protocol
is the one whose file name starts with `KF_protokoll` (`KF_protokoll_20251127.pdf`,
`KF_protokoll_20261029.signerad.pub.pdf`). The other documents on the page
are snabbprotokoll, yttrandeprotokoll, protokollsutdrag and the protocols of
immediate adjustment. A meeting page that links two protocols is an error.

The portal starts in 2023. The protocols of the 2022–26 term's first meetings
(October–December 2022) are not there, so session 2022/23 begins on
2023-01-26.

Locally, downloaded protocols are cached in `data/raw/kf_votes/<date>.pdf`,
which is git-ignored. The scheduled workflow instead keeps them on the data
branch, in `data/processed/kf_votes/protocols/<date>.pdf` on `data/kf-votes`,
committed with the outputs, so the build never depends on goteborg.se still
serving an old protocol. `data/processed/kf_votes/manifest.json` records each
protocol's URL, file name, size, SHA-256 and retrieval time.

- **Daily update.** It reads this year's listing (and last year's in January)
  and visits only meetings with no protocol in the manifest yet, plus those
  at most 45 days old.
- **Missing cache file.** A protocol that is missing from the cache is
  downloaded again. If its hash changed, it is recorded as replaced.
- **Request pacing.** Requests are at least one second apart.
- **Retries.** A request with no answer within 30 seconds, a connection
  error, HTTP 5xx or 429 is retried after 1, 5 and 15 minutes. HTTP 4xx and
  pages that cannot be read fail at once.

## Reading a protocol (`parse.py`)

Each roll-call vote has an attachment (*bilaga*) listing all 81 seats:
`Namn  Parti  Plats  Funktion  Resultat`.

The tables come in two layouts, and both are read:

| | Until 2026-09 | From 2026-10 (signed protocols) |
|---|---|---|
| Heading | `Bilaga N` | `BILAGA N` |
| Totals | `Antal Ja: … Antal Nej: … Antal Avstår: … Antal Frånv: … Antal Kvittade: …` on one line | One total per line (`Antal Avstår (räknas för sig): 0`) |
| Column header | Once | On every page |
| Signature page | None | Follows the last table |

Text that is not part of a table is skipped:

- page headers and page numbers;
- the rest of a name too long for its column, which is joined to the name.

A table must list seats 1..81 exactly once, with no name twice.

**The minutes.** In the minutes, the paragraph (`§ 490 Ärendenummer
SLK-2025-00862`, title on the next line) that holds a vote ends with:

> Omröstningen utfaller med 40 Ja mot 37 Nej. … Hur var och en röstar framgår av bilaga 2.

From that paragraph the parser reads:

- **the heading** (`Omröstning`, `Huvudvotering`, `Omröstning - motförslag i
  huvudvoteringen`);
- **the approved proposition** (`Godkänd voteringsproposition: ”Ja för bifall
  till kommunstyrelsens förslag. Nej för bifall till …”`);
- **the announced result.**

A `§ N … forts.` line, or a repeat of the paragraph's own heading, continues
the paragraph. Only "*röstar* framgår av bilaga N" counts as a reference to a
vote.

**Which tables are used.** A table is used when its rows add up to its own
printed totals, or to the result the minutes announce. Absent and *kvittad*
members both count as Frånvarande. Otherwise the table is left out and listed
in `votes.json` `excluded_votes` with the reason. Any disagreement is written
to the summary's `notes`.

Two protocols in 2023-01 .. 2026-11 need this:

- **2024-12-12, bilaga 7.** The table repeats bilaga 6's rows (67 Ja,
  14 Nej), while the table and the minutes say 43 Ja, 29 Nej, 9 Avstår. It is
  excluded.
- **2025-04-24, bilaga 3.** The totals line says "Avstår 1, Frånv 0". The rows
  and the minutes say 0 Avstår, 1 Frånvarande. It is used.

## From tables to the riksdag schema (`build.py`)

| Riksdag field | KF value |
|---|---|
| `votering_id` | `<meeting date>-b<bilaga>`, e.g. `2025-11-27-b2` |
| `rm` (session) | 15 October .. 14 October: `2025/26` is 2025-10-15 .. 2026-10-14 |
| term | the four sessions from the 15 October after an election (`2022-26`, `2026-30`). A new council takes office on 15 October. |
| `beteckning` | the paragraph, `§ 490` |
| `punkt` | the bilaga number |
| `title` | the paragraph's heading |
| `punkt_title` | the approved proposition, which says what Ja and Nej meant |
| `committee` | none (KF has no committees in this sense) |
| member id | the name as printed, as a slug (`aslan-akbas`). Substitutes (*ersättare*) appear under their own names on the seat they fill. |
| `document_url` | added: the protocol PDF |

`blocs` is null: there is no prime-minister vote, and Göteborg has no
formally declared government and opposition.

The summary's `rules` are the riksdag rules plus the KF-specific ones:
`seats`, `analysis_set`, `source`, `sessions`.

**Analysis set.** It holds main votes on the matter itself. A vote is in the
browser but not in the analysis when it is:

- **the vote that picks the counter-proposal in a main vote.** Its heading
  mentions *motförslag*, and it is recorded as `votering: "motförslag"`.
- **a procedural vote,** recorded as `avser: "procedur"`. Its proposition
  matches `PROCEDURAL_PROPOSITION` in `constants.py`. That covers deciding
  the matter today rather than sending it back or postponing it, and whether
  a question or interpellation may be put.

**Counts for 2023-01 .. 2026-11.**

| Vote type | Votes |
|---|---|
| Main votes on substance | 391 |
| Procedural | 67 |
| Motförslag | 6 |
| **Total** | **464** |

Session 2026/27 had 21 votes by 2026-11-26.

## Outputs and website

The outputs live under `data/processed/kf_votes/`:

```
<YYYY-ZZ>/votes.json
<YYYY-ZZ>/summary.json
term-<YYYY-ZZ>/summary.json
manifest.json
```

They use the riksdag file roles. `votes.json` has `seats: 81` and `body`.

The website layout is the riksdag one (`scripts.riksdag_votes.site`), written
to `files/goteborg-kf/` on edvinli.github.io. Every session and term is
rebuilt on each run. A file whose content did not change (apart from its
provenance) is left untouched.

## Scheduled update (`.github/workflows/kf-votes.yml`)

The workflow runs daily at 06:11 UTC and works like the riksdag workflow.

- **Data branch.** It keeps the outputs on the append-only branch
  `data/kf-votes`. It never writes simulator main.
- **Website copy.** It copies `files/goteborg-kf/` to website master after the
  same wait for publication, rendering and benchmark runs. It never pushes in
  18:30–22:00 UTC.
- **Git steps.** It uses `scripts/kf_votes/publish.py`. That is
  `scripts/riksdag_votes/publish.py` with this pipeline's two targets, and it
  refuses every other path and branch.
- **Dispatch inputs.** `dry_run` defaults to true. `crawl_all` looks at every
  year instead of only the current one.
- **Portal outages.** If goteborg.se still cannot be reached after the
  retries, the build rebuilds from the cached protocols and exits 75. The run
  passes with a warning, unless the previous completed run also failed or was
  also unreachable; then it fails and the failure issue is opened or
  commented (`scripts/kf_votes/outage.py`). A protocol missing from the cache
  still fails the run.

## Caveats

- **Names.** Names are the identity. A member who changes name appears as two
  people, and two members with the same name would be merged; the build fails
  if one vote has two seats with the same id.
- **Kvittning.** It is counted as absence, as in the riksdag pipeline.
- **Roll-call votes only.** Most decisions are taken without a roll call,
  so the votes are the contested ones.
- **Text layout.** The parse depends on pdftotext's layout. A new layout
  fails the build (seats, totals) rather than producing wrong votes.
