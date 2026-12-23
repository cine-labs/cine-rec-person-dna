# cine-rec-person-dna

[![CI](https://github.com/cine-labs/cine-rec-person-dna/actions/workflows/ci.yml/badge.svg)](https://github.com/cine-labs/cine-rec-person-dna/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

> **Not "is this director good", but "what kind of director is this".**

A profile of **quality, taste and character** for every director, actor and crew
member, built from the TMDB data [cine-rec-engine](https://github.com/cine-labs/cine-rec-engine)
already mirrors, and folded back onto every title so the engine can say *"same
creative circle"* or *"director tells similar stories"*.

```
Akira Kurosawa · director · 8 credits · 1952–1985

  quality    score 7.99 · lift +0.15 · consistency 0.76 · niche +2.10
  genres     Drama 54% · History 14% (x9.8 vs catalog) · Action 14%
  themes     japan, samurai, jidaigeki
  character  non_english +2.3 · era −1.6 · budget −1.1 · runtime +1.0
  circle     Hideo Oguni (6) · Takashi Shimura (6) · Toshirō Mifune (5)
```

`niche +2.10`: rated far above how widely his films are seen, the highest of any
director with 5+ credits in the catalog. That kind of reading, for 1,104 profiles, from
830 titles, in about 10 seconds.
[More profiles →](examples/sample_demo.md)

## What it answers

| Question | From |
|---|---|
| Who rates above their genre, not just above average? | `lift`: rating minus a ridge fit on genre + decade + medium |
| Who is better than they are famous? | `niche`: z(score) − z(reach) within the role |
| What does this director keep coming back to? | NMF topics over TMDB keywords, mood tags as a separate tone profile |
| How dark, long, expensive or franchise-bound is their work? | 11 style axes, z-scored against the same role |
| Who do they keep working with? | repeat collaborators + an SVD of the person × title graph |
| Which other directors are like this one? | block-wise similarity, every match explained per block |
| Which titles were made by the same kind of people? | the title DNA: one vector per title, usable as a cre embedding space |

Every rating-type number is shrunk, twice: a Bayesian rating per title
(150 pseudo-votes) and a pull toward the role mean per person (3 pseudo-credits).
Three 9.5s on 12 votes each do not beat a 30-film career. The full derivation is in
[docs/methodology.md](docs/methodology.md).

## Quick start

No database and no API key needed: cre ships an 830-title demo catalog with full
credits.

```bash
git clone https://github.com/cine-labs/cine-rec-person-dna && cd cine-rec-person-dna
pip install -e ".[dev]"
CRE=../cine-rec-engine            # a cine-rec-engine checkout

person-dna build   --jsonl $CRE/demo/data/titles.jsonl.gz --out build/
person-dna show    "Hayao Miyazaki" --role director --build build/
person-dna similar "Hans Zimmer" --role composer --build build/
person-dna rank    director --by niche --build build/
person-dna titles  "Seven Samurai" --build build/ --jsonl $CRE/demo/data/titles.jsonl.gz
```

```python
from cine_rec_person_dna import build, load_jsonl

dna = build(load_jsonl("titles.jsonl.gz"))
dna.show("Christopher Nolan", role="director")
dna.similar("Christopher Nolan", role="director", k=5)
```

Every command and flag: [docs/cli.md](docs/cli.md).

## What a profile holds

One row per (person, role) with 3+ credits in that role, so a director who also
writes gets two rows. Every average is weighted by billing (`1/(1 + cast_order)` for
actors, 1 for crew): a lead counts more than a cameo.

| Block | What it is | Reads as |
|---|---|---|
| **quality** | shrunk score, lift, consistency, trajectory, reach, niche, hit rate | `score 7.95, lift +0.64, niche −0.53` |
| **genre** | credit-weighted, TF-IDF for similarity, plain shares for reading | `Thriller 18% (x2.7 vs catalog)` |
| **topic** | NMF over TMDB keywords, meta and mood tags removed | `gangster, organized crime, mafia` |
| **tone** | TMDB mood tags as their own profile | `complex 43% (x6.4)` |
| **style** | 11 character axes, z-scored within the role | `dark +1.8, runtime +1.2` |
| **collab** | repeat collaborators + SVD of the person × title graph | `Thelma Schoonmaker (5)` |
| **overview** | centroid of the title overview embeddings | — |

## Plugging into cine-rec-engine

Three levels, from no engine change at all to the full layer
([docs/integration.md](docs/integration.md)):

**1. Today, no cre change:** write the title DNA as a pgvector column and register it
as an embedding space. cre's KNN recall and cosine feature then run on *who made it*
instead of *what the overview says*.

```bash
person-dna build --dsn $DATABASE_URL --write-db --embedding-column embedding_crew
```

```python
from cine_rec_person_dna.cre_compat import register_space

register_space()                       # REC_MODELS["crew"]
await rec.find_similar(129, rec_model="crew")
```

| Seed | cre default space, top 8 | `crew` space, new in top 8 |
|---|---|---|
| Spirited Away | Howl's Moving Castle, The End of Evangelion, Hotarubi no Mori e, Princess Mononoke, ... | From Up on Poppy Hill, The Boy and the Heron, Pom Poko |
| The Godfather | Part II, The Rainmaker, The Conversation, A Clockwork Orange, Scarface, ... | Apocalypse Now, Kill Bill |

**2. Deeper credits:** cre stores 5 cast and 5 crew jobs per title.
[A 10-line ingest patch](cre-patches/ingest-deeper-credits.diff) makes that
configurable. On the demo DB, profiles go from **408 to 1,096**, writers from 5 to 61,
and editors, producers and casting directors appear, while cre's own top 20 for 10
seeds stays **identical, ids and scores**. Or skip the patch and pull full credits
once with `person-dna fetch`.

**3. The layer:** with cine-rec-engine 1.4 or later, the package is picked up from its
entry point with `CINE_REC_LAYERS=person_dna`: an enricher, six features
(`director_dna`, `director_style`, `cast_persona`, `crew_signature`, `collab_circle`,
`auteur_overview`), a `kindred_directors` recall channel, a `lead_actor_decay`
reranker and the `crew` space. Every feature starts at weight 0: the layer shows up
in explanations without moving the ranking until cre's `tune_weights.py` fits it.
The whole layer takes ~40 ms per request, so give it its own budget
([integration guide](docs/integration.md#budget)).

Storage is its own schema, `ext_person_dna`, replaced atomically per build. Nothing is
written to cre's catalog except the optional embedding column.

## Measured

On a 12-thread laptop CPU, Python 3.12:

| | |
|---|---|
| Demo catalog (830 titles, 19.6k credits) → 1,104 profiles | ~12 s |
| cre DB, stock ingest → 408 profiles, 597 titles with DNA | ~5 s |
| Synthetic 20k titles, 285k credits → 2,219 profiles | ~50 s, half of it NMF on random keywords |
| The layer inside `cine-rec serve`, per request | enricher 2 × 13 ms, channel 8 ms, features 6 ms, reranker 0.5 ms |
| Test suite (offline / with a seeded Postgres) | 38 + 1 tests, ~5 s |

`examples/sample_demo.md` is regenerated in CI and must match byte for byte, so any
change to the profile math shows up as a diff in review.

## Documentation

- [docs/methodology.md](docs/methodology.md): how every number is computed
- [docs/integration.md](docs/integration.md): the three ways into cre, storage, caching
- [docs/cli.md](docs/cli.md): CLI and Python API reference
- [examples/sample_demo.md](examples/sample_demo.md): ten full profiles, leaderboards,
  nearest titles
- [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) ·
  [SECURITY.md](SECURITY.md)

## Repo layout

```
cine_rec_person_dna/
  catalog.py     in-memory catalog; TMDB job → role mapping, credit weights
  sources.py     load_jsonl (TMDB payloads, cre demo dump) · load_postgres (cre mirror)
  titles.py      per-title signals: Bayesian rating, lift, topics, tone, style flags
  profiles.py    per-person blocks, similarity, the readable profile
  title_dna.py   profiles folded onto titles; the embedding
  build.py       one build = profiles + title DNA + kindred directors; save/load
  store.py       ext_person_dna writes, migrations, the embedding column
  layer.py       the cre layer: enricher, features, recall channel, reranker
  fetch.py       full credits from TMDB, resumable
  cli.py         person-dna
  sql/           schema migrations
cre-patches/     the deeper-credits ingest patch for cre
examples/        make_sample.py → sample_demo.md
benchmarks/      synthetic build + per-request cost
tests/           offline suite + one live-Postgres test
```

## Development

```bash
make install            # pip install -e ".[dev]"
make test               # offline, synthetic catalog
make lint
make sample CRE_DEMO=$CRE/demo/data/titles.jsonl.gz      # regenerate the sample
PERSON_DNA_TEST_DSN=postgresql://... make test-integration
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the ground rules.

## Known limits

- **Topics are only as good as TMDB keywords.** On the 830-title demo some topics
  are mixed ("magic, cat, parallel world"), and a topic's label comes from its
  strongest keywords catalog-wide: Nolan's superhero topic is labelled with MCU
  keywords because most superhero films in the catalog are MCU. Both sharpen on a
  full catalog.
- **Tone tags are recent on TMDB** and missing on many older titles, so tone shares
  are shrunk and a person needs several tagged titles to show one.
- **A small catalog makes crew mirror their director.** Joe Hisaishi's profile on
  the demo is almost Miyazaki's, because they share the same six films.
- **A title with nobody profiled** (a debut director, an unknown cast) has no DNA.
- **The layer needs cine-rec-engine 1.4 or later** (layer API 1). It is a required
  dependency, and the import fails with a clear error when cre is missing or speaks
  another layer API, rather than falling back to local copies of the types. The layer
  passes cre's contract kit (`cine_rec_engine.layers.testing`) over the demo catalog.
- **`fetch` has been tested against a local fake TMDB**, not a full live run; it
  needs `TMDB_API_KEY` or `TMDB_READ_TOKEN`.

## License

[MIT](LICENSE). TMDB metadata is © TMDb. This product uses the TMDB API but is not
endorsed or certified by TMDb.
