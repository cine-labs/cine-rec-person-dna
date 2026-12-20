# cine-rec-person-dna

The `person_dna` layer for [cine-rec-engine](https://github.com/cine-labs/cine-rec-engine):
a profile of **quality, taste and character** for every director, actor and
crew member, built from the TMDB data cre already mirrors.

Not "is this director good" but "what kind of director is this": what they
rate beyond their genre, which themes and tones they return to, how dark,
long, expensive or franchise-bound their work is, and who they keep working
with. Profiles are compared person ↔ person, and folded back onto every
title so the engine can say *"same creative circle"* or *"director tells
similar stories"*.

## What a profile holds

One row per (person, role) with 3+ credits in that role. A director who
also writes gets two rows.

| Block | What it is | Readable as |
|---|---|---|
| **quality** | shrunk mean rating, lift over genre/decade, consistency, trajectory, reach, niche, hit rate | `score 7.95, lift +0.64, niche -0.53` |
| **genre** | person × genre, credit-weighted, TF-IDF | `Thriller 18% (x2.7 vs catalog)` |
| **topic** | NMF topics over TMDB keywords (meta-tags and mood tags removed) | `gangster, organized crime, mafia` |
| **tone** | TMDB mood tags as their own profile | `complex 43% (x6.4)` |
| **style** | 11 character axes, z-scored within the role | `dark +1.8, runtime +1.2` |
| **collab** | SVD of the person × title graph + repeat collaborators | `Thelma Schoonmaker (5)` |
| **overview** | centroid of the title overview embeddings | — |

The numbers that need care:

- **score** — Bayesian rating per title (`prior_votes=150`), then a
  credit-weighted mean shrunk toward the role mean with 3 pseudo-credits.
  Three 9.5s on 12 votes each do not beat a 30-film career.
- **lift** — each title's rating minus a ridge fit on genre + decade +
  medium. A horror film at 7.4 is worth more than a documentary at 7.4.
- **niche** — `z(score) - z(reach)` within the role. Positive: rated above
  its fame (Kurosawa +2.1). Negative: crowd-pleaser.
- **trajectory** — weighted slope of rating over career years, per decade,
  only with 4+ dated credits spanning 6+ years.
- **focus** — resultant length of the title topic vectors, corrected for
  career length (otherwise everyone with 30 films looks unfocused).
- **loyalty** — share of titles made with a repeat collaborator.

Every average is weighted by billing (`1/(1 + cast_order)` for actors, 1
for crew), so a lead counts more than a cameo.

Style axes: `dark, light, youth, franchise, tv, non_english, runtime,
budget, era, focus, loyalty`. Genre sets come from cre's own `scoring.py`
when cre is installed, so "dark" means the same thing in both.

## Quick start

```bash
pip install -e ".[dev]"

# 1. try it on cre's bundled demo catalog (830 titles, full credits)
person-dna build --jsonl ../cine-rec-engine/demo/data/titles.jsonl.gz --out build/
person-dna show "Hayao Miyazaki" --role director --build build/
person-dna similar "Hans Zimmer" --role composer --build build/
person-dna rank director --by lift --build build/
person-dna titles "Seven Samurai" --build build/ --jsonl ../cine-rec-engine/demo/data/titles.jsonl.gz
```

`examples/sample_demo.md` is the output of `examples/make_sample.py` on that
catalog.

### On your own mirror

```bash
# straight from the cre tables (5 cast / 5 crew jobs per title today)
person-dna build --dsn $DATABASE_URL --out build/ --write-db

# better: pull full credits once (one TMDB call per title, resumable)
TMDB_API_KEY=... person-dna fetch --dsn $DATABASE_URL --out data/credits.jsonl.gz
person-dna build --jsonl data/credits.jsonl.gz --dsn $DATABASE_URL --out build/ --write-db
```

`fetch` reads the ids from `tmdb_media`, skips titles it already has, and
writes gzipped TMDB payloads. 20k titles at 35 req/s is about 10 minutes.
`--min-votes 50` skips the long tail. `TMDB_READ_TOKEN` (v4 bearer) works too.

## Plugging into cre

### Today, without touching cre's code

cre already uses any vector column on `tmdb_movies` / `tmdb_tv` as an
embedding space once it is registered in `model_spaces.REC_MODELS`. The
title DNA can be that column:

```bash
person-dna build --dsn $DATABASE_URL --write-db --embedding-column embedding_crew
```

```python
from cine_rec_person_dna.cre_compat import register_space
register_space()               # REC_MODELS["crew"] = {"column": "embedding_crew", ...}
await rec.initialize(pool)
await rec.find_similar(129, rec_model="crew")
```

KNN recall and the cosine feature then run on *who made it* instead of
*what the overview says*. On the demo DB, Spirited Away → Princess
Mononoke, Howl's Moving Castle, From Up on Poppy Hill, Kiki's Delivery
Service, Pom Poko; The Godfather → Part II, Scarface, The Conversation,
The Irishman. Adding the line to `model_spaces.py` by hand does the same.

The column needs pgvector. Its size is `taste_dim × 3 + collab_dim`
(259 on the demo); rebuilding with another size recreates the column.
Titles where nobody has a profile get NULL and are skipped by KNN.

### Deeper credits (recommended)

`cre-patches/ingest-deeper-credits.diff` makes the ingest depth
configurable:

```bash
git apply cre-patches/ingest-deeper-credits.diff
CINE_REC_CAST_TOP_N=15 \
CINE_REC_CREW_JOBS_EXTRA="Screenplay,Novel,Story,Editor,Producer,Casting,Production Design" \
    python -m ingest.cli bootstrap --force --skip-genres   # once, re-fetches what you have
```

After that, the daily `refresh` keeps the deeper credits for new and
changed titles.

Core scoring only reads the first 5 billed cast and the five original
jobs, so scores do not change: on the demo DB, 10 seeds × top 20 were
identical before and after. Profiles go from 408 to 1,096 rows (writers
5 → 61, editors/producers/casting appear).

### With the layer seam

Once cre has `cine_rec_engine.layers`, the package is picked up by its
entry point and enabled with `CINE_REC_LAYERS=person_dna`. It registers:

| Component | Name | What it does |
|---|---|---|
| Enricher | `title_dna` | one query for all seeds + candidates into `ext["person_dna"]` |
| FeatureProvider | 6 features | `director_dna`, `director_style`, `cast_persona`, `crew_signature`, `collab_circle`, `auteur_overview` |
| RecallChannel | `kindred_directors` | titles by the 10 directors closest to the seed's director (precomputed, no ANN) |
| Reranker | `lead_actor_decay` | 3rd+ result with the same lead actor decays (0.85, 0.72, 0.6) |
| EmbeddingSpace | `crew` | the `embedding_crew` column above |

All six features start at weight 0: the layer runs and shows up in
explanations without moving the ranking until `eval/tune_weights.py
--layers person_dna` fits them. `compute_batch` on 20 seeds × 150
candidates takes ~1.2 ms (budget 10 ms).

The API types in `_api.py` mirror the planned `layers.api` and switch to
cre's own as soon as it exists.

## Storage

Schema `ext_person_dna` (migration `sql/0001_init.sql`, tracked in
`cine_rec_layer_migrations`): `person_profile`, `title_dna`, `topic_terms`,
`kindred`, `meta`. Plain `real[]`, no pgvector needed. A build replaces the
previous one in one transaction and bumps `meta.build_id`, which is the
layer's `cache_token()`.

Nothing is written to cre's catalog except the optional embedding column.

## Config

`Config` (and `[person_dna] config = {...}` in `layers.toml`):
`min_credits=3`, `confident_credits=5`, `shrink=3.0`, `prior_votes=150`,
`n_topics=32`, `collab_dim=64`, `topic_min_df=3`, `topic_max_df=0.15`,
`block_weights` for person ↔ person similarity
(`genre .2, topic .25, tone .1, style .2, overview .15, collab .1`).

## Tests

```bash
pytest -q                                       # offline, synthetic catalog
PERSON_DNA_TEST_DSN=postgresql://... pytest -q  # + a real cre DB (demo seed is enough)
python benchmarks/bench_build.py --titles 20000 # ~15 s build, ~1.2 ms per request
```

## Known limits

- Topics are only as good as TMDB keywords. On the 830-title demo some
  topics are mixed ("magic, cat, parallel world"); they sharpen on a full
  catalog.
- Tone tags are recent on TMDB and missing on many older titles, so tone
  shares are shrunk and a person needs several tagged titles to show one.
- A title with nobody profiled (debut director, unknown cast) has no DNA.
- `fetch` and the full-catalog build were not run against live TMDB here;
  they need `TMDB_API_KEY`.
