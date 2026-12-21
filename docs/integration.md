# Plugging into cine-rec-engine

There are three ways in, from no engine change at all to the full layer. Each one
works on its own; the later ones build on the earlier ones.

| | What you get | Changes to cre |
|---|---|---|
| [1. The `crew` embedding space](#1-the-crew-embedding-space) | KNN recall and the cosine feature run on *who made it* | none |
| [2. Deeper credits](#2-deeper-credits) | ~2.7× more profiles, new roles | a 10-line ingest patch |
| [3. The layer](#3-the-layer) | 6 features, a recall channel, a reranker, explanations | cre 1.4+ (`CINE_REC_LAYERS`) |

Everything below was run against a Postgres seeded with cre v1.3.1's demo catalog
(`demo/seed.py`, 830 titles).

## 1. The `crew` embedding space

cre treats any vector column on `tmdb_movies` / `tmdb_tv` as an embedding space once
it is registered in `model_spaces.REC_MODELS`. The [title DNA](methodology.md#title-dna)
can be that column:

```bash
person-dna build --dsn $DATABASE_URL --write-db --embedding-column embedding_crew
```

```python
from cine_rec_person_dna.cre_compat import register_space

register_space()                 # REC_MODELS["crew"] = {"column": "embedding_crew", ...}
rec = RecommendationService()
await rec.initialize(pool)
await rec.find_similar(129, rec_model="crew")
```

`register_space()` is the same one-line mutation as adding the entry to
`model_spaces.py` by hand. Call it before `initialize()`.

Top 8 for two seeds, default space vs `crew`, on the demo DB:

| Seed | Default (`embedding_minilm`) | `crew` |
|---|---|---|
| Spirited Away | Howl's Moving Castle, The End of Evangelion, Hotarubi no Mori e, Princess Mononoke, Kiki's Delivery Service, Perfect Blue, My Neighbor Totoro, Look Back | Princess Mononoke, Howl's Moving Castle, Kiki's Delivery Service, **From Up on Poppy Hill**, My Neighbor Totoro, **The Boy and the Heron**, **Pom Poko**, The End of Evangelion |
| The Godfather | The Godfather Part II, The Rainmaker, The Conversation, A Clockwork Orange, Scarface, A Bronx Tale, The Irishman, High and Low | The Godfather Part II, Scarface, The Conversation, The Rainmaker, The Irishman, High and Low, **Apocalypse Now**, Kill Bill: The Whole Bloody Affair |

Same engine, same 22-feature scorer; only the vector behind KNN recall and the
cosine feature changed. Spirited Away pulls in three more Ghibli films; The Godfather
pulls in Coppola's Apocalypse Now.

Details:

- The column needs pgvector. Its size is `3 × taste_dim + collab_dim` (259 on the
  demo). A rebuild with a different size drops and recreates the column.
- Titles where nobody has a profile get NULL and are skipped by KNN. On the demo,
  597 of 830 titles get a vector (520 movies, 77 tv) from cre's default 5 cast /
  5 crew; deeper credits raise that.
- `--write-db` is optional for this path; the column alone is enough.

## 2. Deeper credits

cre's ingest keeps the first 5 billed cast and five crew jobs per title (Director,
Creator, Writer, Original Music Composer, Director of Photography). That is enough
for ranking, but thin for "who is this person": most films credit their writers as
"Screenplay" or "Story", not "Writer", so the stock DB has only 5 writer profiles.
Two options:

**a) Pull full credits once, outside cre.** One TMDB call per title, resumable:

```bash
TMDB_API_KEY=... person-dna fetch --dsn $DATABASE_URL --out data/credits.jsonl.gz
person-dna build --jsonl data/credits.jsonl.gz --dsn $DATABASE_URL --out build/ --write-db
```

`build` merges the two: credits and keywords from the fetched payloads, overview
embeddings from the DB. 20k titles at 35 req/s take about 10 minutes;
`--min-votes 50` skips the long tail.

**b) Make cre's ingest keep more.** [`cre-patches/ingest-deeper-credits.diff`](../cre-patches/ingest-deeper-credits.diff)
makes the depth configurable:

```bash
cd cine-rec-engine
git apply ../cine-rec-person-dna/cre-patches/ingest-deeper-credits.diff
CINE_REC_CAST_TOP_N=15 \
CINE_REC_CREW_JOBS_EXTRA="Screenplay,Novel,Story,Editor,Producer,Casting,Production Design" \
    python -m ingest.cli bootstrap --force --skip-genres   # once, re-fetches what you have
```

After that, the daily `refresh` keeps the deeper credits for new and changed titles.

Measured on the demo catalog, seeded once with the stock ingest and once with the
patch and the settings above:

| | Stock | Patched |
|---|---|---|
| `tmdb_cast` rows | 4,019 | 11,048 |
| `tmdb_crew` rows | 2,790 | 8,467 |
| Profiles | 408 | 1,096 |
| actor / writer | 248 / 5 | 597 / 61 |
| editor / producer / casting / designer | — | 70 / 91 / 88 / 34 |
| cre `find_similar`, 10 seeds × top 20 | | **identical ids and scores** |

Core scoring only reads the first 5 billed cast and the original crew jobs, so the
patch changes no score; the extra rows only feed layers.

## 3. The layer

cre 1.4 added the layer API (`cine_rec_engine.layers`). The package registers itself
under its entry point:

```toml
# pyproject.toml
[project.entry-points."cine_rec_engine.layers"]
person_dna = "cine_rec_person_dna:LAYER"
```

Installing it and setting `CINE_REC_LAYERS=person_dna` enables it. `cine-rec-engine>=1.4,<2`
is a required dependency: the API types in [`_api.py`](../cine_rec_person_dna/_api.py)
are cre's own, and the import checks cre's `API_VERSION` against the one the layer is
written for (1). A missing cre raises `ImportError`, and another API version raises
`LayerApiMismatch`, both at import, so the layer never runs against a contract it was
not written for.

`tests/test_contract.py` runs cre's contract kit over the layer: the shape checks with
no database, and every check (migrations, Enricher, channel, feature budget) against a
demo database with `PERSON_DNA_TEST_DSN` set.

### Components

| Kind | Name | What it does |
|---|---|---|
| Enricher | `title_dna` | one query for all seeds and candidates; puts the title's side vectors in `ext["person_dna"]` |
| FeatureProvider | 6 features | see below; all cosine-type matrix products over seeds × candidates |
| RecallChannel | `kindred_directors` | up to 40 titles per seed by the 10 directors closest to the seed's director (precomputed table, no ANN) |
| Reranker | `lead_actor_decay` | the 3rd, 4th and 5th+ result with the same lead actor are scaled by 0.85, 0.72, 0.6 |
| EmbeddingSpace | `crew` | the `embedding_crew` column from path 1 |
| Job | `build` | full rebuild from the cre catalog into `ext_person_dna` |

### Features

| Feature | Explanation label | Value |
|---|---|---|
| `director_dna` | similar directing style | cosine of the directors' taste vectors |
| `director_style` | similar directing temperament | `exp(−‖a − b‖² / 2A)` over the 11 style z-scores: 1 for the same temperament, ≈0.37 for two random directors |
| `cast_persona` | similar kind of cast | cosine of the cast sides |
| `crew_signature` | similar creative team | cosine of the writer/DP/composer/editor sides |
| `collab_circle` | same creative circle | cosine of the collab sides |
| `auteur_overview` | director tells similar stories | cosine of the directors' overview centroids |

**All six start at weight 0.** Enabling the layer changes nothing in the ranking: it
runs, and its features appear in explanations. Weights are fitted with cre's own
`eval/tune_weights.py --layers person_dna`; this package never sets them.

`compute_batch` for 20 seeds × 150 candidates takes 2.5–4.5 ms on a laptop CPU, well
inside the 10 ms per-layer budget. A missing side (no profiled director, no cast)
gives 0 for that pair, never NaN.

### Caching

`cache_token()` returns `meta.build_id` from the layer's schema, re-read at most once
a minute. A new build bumps it, so cre's cached recommendations computed on the old
profiles expire.

### Config

`setup()` receives the `[person_dna]` table of cre's `layers.toml`:

```toml
[person_dna]
config = { min_credits = 3, n_topics = 32, shrink = 3.0 }
```

The keys are the fields of [`Config`](cli.md#python-api). Unknown keys are ignored.

## Storage

Schema `ext_person_dna`, created by [`sql/0001_init.sql`](../cine_rec_person_dna/sql/0001_init.sql)
and tracked in `public.cine_rec_layer_migrations` (layer, migration id, sha256). An
applied migration whose file changed raises instead of silently diverging.

| Table | Rows | Read by |
|---|---|---|
| `person_profile` | one per (person, role): quality, genre/topic/style/overview/collab vectors, the readable `summary` jsonb | tools, debugging |
| `title_dna` | one per title with any DNA: the side vectors and `lead_ids` | the `title_dna` enricher (request path) |
| `topic_terms` | keyword weights per topic | labels |
| `kindred` | 10 nearest directors per director | the `kindred_directors` channel (request path) |
| `meta` | `build_id`, field orders, dimensions | `cache_token()` |

Vectors are plain `real[]`: the schema itself needs no pgvector. A build replaces the
previous one in **one transaction** (truncate + `COPY`), with the new `build_id` last;
readers see either the old profiles or the new ones, never half of each.

**Nothing is written to cre's catalog or user tables**, with one exception: the
optional `embedding_crew` column of path 1, written only when
`--embedding-column` is given.
