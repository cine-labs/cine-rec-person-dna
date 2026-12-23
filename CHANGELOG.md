# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Fixed

- The `title_dna` enricher timed out inside cre (20 ms budget), so every feature
  read 0. asyncpg turned each `real[]` element into a Python float, ~15 ms for 300
  candidates. The build now also stores each title packed (migration
  `0002_packed_title_dna`), and the enricher hands it on as one base64 float32
  string per title, which is the JSON cre requires. Rows from an older build are
  still read, from the arrays.

### Changed

- **cine-rec-engine is a required dependency** (`>=1.4,<2`). The layer API
  types in `_api.py` now come only from `cine_rec_engine.layers.api`; the
  local copies are gone. Importing the package without cre raises an
  `ImportError` that names the requirement, and a cre whose `API_VERSION` is
  not the one the layer is written for (1) raises `LayerApiMismatch`. Before,
  both cases fell back silently to local types and defaults.
- The genre and keyword sets in `titles.py` and the table names in
  `sources.py` come from cre directly. A broken cre table map now raises
  instead of silently reading the default table names.
- CI pins cre's demo catalog to `v1.4.0`.
- `ext["person_dna"]` now holds `dna`, `dims`, `dir_overview` and `lead_ids`.
- Docs: the layer runs end to end against cre's layer API; measured hook times and
  a recommended budget (`timeout_ms` 40, `CINE_REC_LAYERS_BUDGET_MS` 100). The
  config example is cre's JSON file, not TOML.

### Added

- `tests/test_contract.py`: cre's layer contract kit over the layer, with
  synthetic titles and, with `PERSON_DNA_TEST_DSN`, over the demo catalog.
- `tests/test_api.py`: the API types are cre's, and a missing cre or another
  API version fails the import.

## [0.1.0] — 2026-12-20

First release of the `person_dna` layer for
[cine-rec-engine](https://github.com/cine-labs/cine-rec-engine): a profile of
quality, taste and character for every director, actor and crew member, built
from the TMDB data cre already mirrors.

### Added

- **Profile build** — one row per (person, role) with 3+ credits, every
  average weighted by billing. Blocks: `quality` (Bayesian rating per title,
  shrunk toward the role mean; lift over a genre + decade + medium fit;
  consistency, trajectory, reach, niche, hit rate), `genre` (credit-weighted
  TF-IDF), `topic` (NMF over TMDB keywords, meta and mood tags removed),
  `tone` (mood tags as their own profile), `style` (11 character axes,
  z-scored within the role), `collab` (SVD of the person × title graph plus
  repeat collaborators), `overview` (centroid of the title overview
  embeddings). Person ↔ person similarity follows `block_weights`.
- **Title DNA + `embedding_crew`** — profiles folded onto every title
  (`director`, `cast`, `crew`, `collab`, `dir_overview` vectors and the lead
  ids). `person-dna build --embedding-column embedding_crew` writes it as a
  pgvector column on `tmdb_movies` / `tmdb_tv`, which cre uses as the `crew`
  embedding space (`cre_compat.register_space`) for KNN recall and the cosine
  feature. Titles where nobody has a profile get NULL and are skipped by KNN.
- **Kindred directors** — the 10 closest directors per director, precomputed
  into `ext_person_dna.kindred`; the `kindred_directors` recall channel reads
  them in one query, no ANN.
- **Postgres store** — schema `ext_person_dna` (`person_profile`,
  `title_dna`, `topic_terms`, `kindred`, `meta`; plain `real[]`, no pgvector
  needed), migration `sql/0001_init.sql` tracked in
  `cine_rec_layer_migrations`. A build replaces the previous one in one
  transaction and bumps `meta.build_id`, the layer's `cache_token`.
- **`person-dna` CLI** — `build` (from `--jsonl` and/or `--dsn`), `fetch`,
  `migrate`, `show`, `similar`, `rank`, `titles`.
- **TMDB credits fetch** — `person-dna fetch` pulls full credits + keywords
  per title (`TMDB_API_KEY` or `TMDB_READ_TOKEN`), gzipped payloads;
  `--min-votes` skips the long tail. 20k titles at 35 req/s is about 10
  minutes. Resumable even after a hard kill: the damaged tail is cut off
  before appending, so the file stays readable end to end.
- **cre layer adapter** — entry point `cine_rec_engine.layers`, enabled with
  `CINE_REC_LAYERS=person_dna`: enricher `title_dna`, six features
  (`director_dna`, `director_style`, `cast_persona`, `crew_signature`,
  `collab_circle`, `auteur_overview` — all at weight 0 until fitted), recall
  channel `kindred_directors`, reranker `lead_actor_decay`, embedding space
  `crew`. The API types in `_api.py` mirror the planned `layers.api` and
  switch to cre's own as soon as it exists.
- **`cre-patches/ingest-deeper-credits.diff`** — makes cre's ingest depth
  configurable (`CINE_REC_CAST_TOP_N`, `CINE_REC_CREW_JOBS_EXTRA`) so
  profiles see more than the 5 cast / 5 crew jobs per title cre stores by
  default. Core scoring is unchanged.
- `examples/make_sample.py` → `examples/sample_demo.md` (the demo output CI
  checks byte-for-byte), `benchmarks/bench_build.py`.
