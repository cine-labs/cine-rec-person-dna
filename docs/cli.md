# CLI and Python API

`person-dna` is the command line of `cine-rec-person-dna` (entry point
`cine_rec_person_dna.cli:main`). `$CRE` below is a cine-rec-engine checkout and
`build/` is a folder written by `person-dna build`. Anything that touches Postgres
needs the `db` extra (asyncpg), `fetch` needs the `fetch` extra (aiohttp). Every
subcommand accepts `-h` / `--help`.

| Command | What it does |
|---|---|
| `build` | Build profiles + title DNA from jsonl and/or the cre DB, save to folder/DB |
| `fetch` | Pull full credits + keywords from TMDB for known titles (resumable) |
| `migrate` | Create/upgrade the `ext_person_dna` schema in Postgres |
| `show` | Print one person's readable profile (JSON) |
| `similar` | People with the closest profiles |
| `rank` | Leaderboard of a role on one quality field or style axis |
| `titles` | Nearest titles to one title, by who made them |

## build

Builds a `Catalog` from the given sources, then the profiles and the title DNA, and
saves the result to a folder (`--out`) and/or Postgres (`--write-db`,
`--embedding-column`). At least one of `--jsonl` / `--dsn` is required.

| Flag | Default | Meaning |
|---|---|---|
| `--jsonl FILE...` | — | TMDB payload files (`.jsonl`, `.jsonl.gz`), zero or more |
| `--dsn DSN` | `$DATABASE_URL` | Read the catalog cre mirrors in Postgres |
| `--overview-column COL` | `embedding_minilm` | DB column with the overview embeddings |
| `--out DIR` | not saved | Save the build to this folder |
| `--write-db` | off | Replace `ext_person_dna.*` with this build |
| `--write-dsn DSN` | `--dsn` | Write to another DB than `--dsn` reads |
| `--embedding-column COL` | off | Title DNA as a pgvector column on movie/tv tables |
| `--min-credits N` | `3` | Credits in a role needed for a profile row |
| `--topics N` | `32` | Number of keyword topics |

- `--jsonl` accepts the cre demo format (`medium`, `payload`, an `embedding_*` list), the
  `fetch` output (`media_type`, `payload`) or bare payloads with a `media_type` field.
  Gzip is detected by content, not by name.
- `--dsn` reads `tmdb_media`, genres, keywords, cast, crew and the embedding column.
  Table names go through cre's registry when cre is importable, so `CINE_REC_SCHEMA_MAP`
  applies here too.
- `--overview-column` defaults to `CINE_REC_EMBEDDING_COLUMN`, else `embedding_minilm`.
  A missing column means no overview centroid, never an error.
- With both `--jsonl` and `--dsn`, the DB is loaded first and the jsonl is merged on
  top: title fields come from the jsonl; an overview embedding, budget or keywords
  missing there are kept from the DB; credits from both are unioned (one credit per
  person, title and role, best billing kept for actors).
- Only `min_credits` and `n_topics` are exposed on the command line; the other
  `Config` fields keep their defaults (see Python API).
- `--write-db` and `--embedding-column` need `--dsn` or `--write-dsn`, run `migrate`
  first, and print row counts as JSON.

```bash
# 1. cre's demo catalog: 830 titles with full credits and overview embeddings
person-dna build --jsonl $CRE/demo/data/titles.jsonl.gz --out build/
# catalog: 830 titles, 19587 credits, 13663 people (2.0s)
# profiles: 1104 (person, role) rows (8.2s)
# saved to build/

# 2. straight from the DB cre already mirrors
person-dna build --dsn $DATABASE_URL --out build/

# 3. full credits from TMDB, merged with the DB, written back as tables + column
person-dna build --jsonl data/credits.jsonl.gz --dsn $DATABASE_URL --out build/ \
    --write-db --embedding-column embedding_crew
```

Progress lines go to stderr. `--out DIR` writes four files:

- `meta.json`: `version`, `build_id` (12 hex chars), the `config`, the row list
  `people` (`[person_id, role]` per profile row, the row order of `profiles.npz`),
  `names`, `genre_names`, `topic_terms`, `tone_names`, `quality_fields`, `style_axes`,
  `partners`, `top_titles`, `title_keys` (the per-title row order), `lead_ids` and
  `kindred` (up to 10 nearest directors per director).
- `profiles.npz`: the profile matrices over `people`: `n_credits`, `first_year`,
  `last_year`, `versatility`, `genre`, `genre_share`, `topic`, `tone`, `tone_share`,
  `tone_catalog_share`, `style`, `style_raw`, `collab`, `genre_catalog_share`,
  `q_<field>` for every quality field, and `overview` when the source had embeddings.
- `title_dna.npz`: the per-title matrices over `title_keys`: `director`,
  `director_style`, `cast`, `crew`, `collab`, and `dir_overview` when present.
- `profiles.jsonl`: one readable profile per line, in the same row order. It is the
  same dict `show` prints: `person_id`, `name`, `role`, `credits`, `confident`,
  `years`, `quality`, `taste` (genres, versatility, themes, tones), `character`
  (axes, stands_out), `circle` (repeat collaborators), `best` (top titles).

What `--write-db` writes: it truncates and refills `ext_person_dna.person_profile`,
`title_dna`, `topic_terms` and `kindred`, then upserts `ext_person_dna.meta`
(`build_id`, `quality_fields`, `style_axes`, `genre_names`, `taste_dim`, `collab_dim`),
all in one transaction so readers never see half a build. It prints
`{"profiles", "titles", "topic_terms", "kindred"}` counts.

What `--embedding-column COL` writes: a `COL vector(dim)` column on `tmdb_movies` and
`tmdb_tv`, with `dim = taste_dim * 3 + collab_dim` (`taste_dim` = genres + topics + 11
style axes). The column is dropped and recreated when the dimension changes; existing
values are reset to NULL, then filled for titles with at least one profiled person
(others stay NULL). Needs the pgvector extension. Prints
`{"column", "dim", "movie", "tv"}`.

## fetch

Pulls one TMDB detail call per title into a gzipped JSONL that `build --jsonl` reads.
`--dsn` or `--ids` is required; credentials are checked before anything else.

| Flag | Default | Meaning |
|---|---|---|
| `--dsn DSN` | `$DATABASE_URL` | Take the ids from cre: non-adult `tmdb_media` rows |
| `--ids FILE` | — | Or a file listing the titles (format below) |
| `--out FILE` | required | Output file, gzipped whatever its name |
| `--min-votes N` | `0` | With `--dsn`: skip titles with fewer votes |
| `--rate N` | `35.0` | Max requests per second (16 concurrent workers) |

`--ids` file: one title per line, `#` comments and blank lines ignored, whitespace
stripped.

```
movie:155
tv:1396
155,movie
155
```

`movie:155` and `155,movie` are the same title; a bare id is a movie. Movie and tv
ids are separate namespaces on TMDB.

Auth: `TMDB_API_KEY` (v3 key, sent as `api_key=`) or `TMDB_READ_TOKEN` (v4 read
token, sent as an `Authorization: Bearer` header). If both are set the token wins;
with neither the command exits. A 401/403 exits too ("TMDB rejected the
credentials").

Each title is one `GET /3/{movie|tv}/{id}` with `language=en-US` and
`append_to_response=credits,keywords` (tv adds `aggregate_credits`). One output line
per title: `{"media_type": ..., "payload": {...}}`. A progress line `fetched N/M` is
printed every 500 titles.

Resume and repair:

- Resume: every complete line already in `--out` yields an `(id, media_type)` key and
  those keys are skipped, so a run that died halfway just continues. Input keys are
  deduplicated. `missing` and `failed` titles wrote nothing, so they are retried on
  the next run.
- Repair: a hard kill leaves a truncated gzip member and usually half a JSON line.
  Before appending, the file is scanned; if the tail is damaged, the complete lines
  are streamed to `FILE.repair` and swapped in atomically (`os.replace`), and
  `repaired` is true. An existing `--out` that is not gzip is refused.

Output (stdout, one JSON object):

| Key | Meaning |
|---|---|
| `skipped` | titles already in the file |
| `todo` | titles this run had to fetch |
| `ok` | titles written |
| `missing` | TMDB answered 404, nothing written |
| `failed` | 429/5xx/network errors through 4 attempts (backoff, `Retry-After` honoured) |
| `repaired` | a damaged tail was cut off |

With nothing to do, the stats are printed without a request.

## migrate

```bash
person-dna migrate --dsn $DATABASE_URL
```

| Flag | Default | Meaning |
|---|---|---|
| `--dsn DSN` | `$DATABASE_URL` | Database to migrate; exits when neither is set |

Applies `cine_rec_person_dna/sql/*.sql` in name order (`0001_init.sql` today), each in
its own transaction, recording the file's sha256 in
`public.cine_rec_layer_migrations` under layer `person_dna`. Applied files are
skipped; an applied file whose checksum changed raises `RuntimeError`. Schema
`ext_person_dna` holds `person_profile`, `title_dna`, `topic_terms`, `kindred` and
`meta`, plain `real[]` columns, no pgvector needed. Prints
`{"applied": ["0001_init"]}` on the first run, `{"applied": []}` after.
`build --write-db` and `build --embedding-column` run the same migration first.

## show / similar

```bash
person-dna show    WHO --build DIR [--role ROLE] [--all]
person-dna similar WHO --build DIR [--role ROLE] [--any-role] [-k N]
```

| Argument | Default | Meaning |
|---|---|---|
| `who` | required | TMDB person id (all digits) or name |
| `--build DIR` | required | Folder written by `build --out` |
| `--role ROLE` | any | Restrict to one role (list below) |
| `-k N` | `10` | `similar`: number of neighbours (accepted by `show`, unused) |
| `--all` | off | `show`: print every matching profile, not only the most credited |
| `--any-role` | off | `similar`: search across roles, not only the anchor's role |

A name is matched case-insensitively: exact match first, then substring. Matching
rows are ordered by credit count. Roles are `director`, `actor`, `writer`, `dp`,
`composer`, `editor`, `producer`, `casting`, `designer` (the TMDB job table in
`catalog.py`).

`show` prints the matching row with the most credits (or the `--role` one) as JSON;
with `--all` it prints the list of every matching row. No match exits with
`no profile for ... (fewer credits than min_credits?)`.

`similar` anchors on that same row and returns the `k` nearest profiles, within the
anchor's role unless `--any-role`. Each hit carries `similarity`, the weighted mean
of the per-block cosines (weights from `Config.block_weights`), and `blocks`, the
per-block cosines; a block missing on either side is omitted. A person without a
profile gives `[]`.

```bash
$ person-dna similar "Hayao Miyazaki" --role director --build build/ -k 3
[
  {
    "person_id": 628,
    "name": "Isao Takahata",
    "role": "director",
    "similarity": 0.6455,
    "blocks": {
      "genre": 0.663,
      "topic": 0.495,
      "tone": 0.243,
      "style": 0.908,
      "overview": 0.615,
      "collab": 0.91
    }
  },
  {
    "person_id": 81718,
    "name": "Mamoru Hosoda",
    "role": "director",
    "similarity": 0.632,
    "blocks": {
      "genre": 0.932,
      "topic": 0.352,
      "style": 0.965,
      "overview": 0.701,
      "collab": -0.036
    }
  },
  {
    "person_id": 77921,
    "name": "Hideaki Anno",
    "role": "director",
    "similarity": 0.3639,
    "blocks": {
      "genre": 0.596,
      "topic": 0.187,
      "tone": 0.418,
      "style": 0.543,
      "overview": 0.341,
      "collab": -0.036
    }
  }
]
```

## rank

```bash
person-dna rank ROLE --build DIR [--by FIELD] [--min N] [-k N]
```

| Argument | Default | Meaning |
|---|---|---|
| `role` | required | Role to rank, e.g. `director`, `composer`, `actor` |
| `--by FIELD` | `lift` | Quality field or style axis to sort by, descending |
| `--min N` | `5` | Only profiles with at least N credits in that role |
| `-k N` | `20` | Number of rows |

Valid `--by` values, anything else raises `ValueError: unknown axis`:

- Quality fields (8): `score`, `lift`, `consistency`, `spread`, `trajectory`, `reach`,
  `niche`, `hit_rate`.
- Style axes (11): `dark`, `light`, `youth`, `franchise`, `tv`, `non_english`,
  `runtime`, `budget`, `era`, `focus`, `loyalty`. These are z-scores within the role.

Rows are `name`, `person_id`, `credits`, the `--by` value, and `score`.

```bash
$ person-dna rank composer --by lift --build build/ -k 3
[
  {
    "name": "Howard Shore",
    "person_id": 117,
    "credits": 9,
    "lift": 0.435,
    "score": 7.85
  },
  {
    "name": "Hans Zimmer",
    "person_id": 947,
    "credits": 16,
    "lift": 0.321,
    "score": 7.77
  },
  {
    "name": "Brian Tyler",
    "person_id": 6041,
    "credits": 5,
    "lift": 0.318,
    "score": 7.81
  }
]
```

## titles

```bash
person-dna titles TITLE --build DIR --jsonl FILE... [-k N]
```

| Argument | Default | Meaning |
|---|---|---|
| `title` | required | Exact title, case-insensitive; first match in `--jsonl` is used |
| `--build DIR` | required | Folder written by `build --out` |
| `--jsonl FILE...` | required | Same payload files as `build`, for the title lookup |
| `-k N` | `10` | Number of titles |

Prints `title`, `media_type` and `similarity` of the nearest titles by the title DNA
embedding (director, cast, crew and collab sides). No such title exits with
`no title ...`; a title without DNA (nobody on it has a profile) gives `[]`.

```bash
$ person-dna titles "Inception" --build build/ \
    --jsonl $CRE/demo/data/titles.jsonl.gz -k 5
[
  {
    "title": "The Dark Knight Rises",
    "media_type": "movie",
    "similarity": 0.933
  },
  {
    "title": "Interstellar",
    "media_type": "movie",
    "similarity": 0.933
  },
  {
    "title": "Batman Begins",
    "media_type": "movie",
    "similarity": 0.929
  },
  {
    "title": "The Dark Knight",
    "media_type": "movie",
    "similarity": 0.91
  },
  {
    "title": "The Prestige",
    "media_type": "movie",
    "similarity": 0.909
  }
]
```

## Python API

Everything in this section is exported by `cine_rec_person_dna`.

```python
import asyncio
from cine_rec_person_dna import Config, PersonDNA, build, load_jsonl, load_postgres

cat = load_jsonl("titles.jsonl.gz")                     # one path or a list of paths
cat = asyncio.run(load_postgres(dsn))                   # or cre's DB (async)
dna = build(cat, Config(min_credits=3, n_topics=32))    # -> PersonDNA
dna.save("build/")
dna = PersonDNA.load("build/")

dna.show("Hayao Miyazaki", role="director")             # list of profile dicts
dna.similar("Hayao Miyazaki", role="director", k=10, same_role=True)
dna.rank("director", by="lift", min_credits=5, k=20)
```

- `load_jsonl(paths, cast_depth=15) -> Catalog`: one path or several, same formats as
  `build --jsonl`. `cast_depth` caps the billed order of the cast that is kept.
- `load_postgres(dsn_or_pool, embedding_column=None, cast_depth=15) -> Catalog`
  (async): a DSN or an asyncpg pool. `embedding_column` defaults to
  `CINE_REC_EMBEDDING_COLUMN` or `embedding_minilm`; a missing column is ignored.
- `build(cat, config=None, kindred_k=10) -> PersonDNA`. Several catalogs are combined
  first with `cine_rec_person_dna.catalog.merge`, as `build --jsonl --dsn` does.
- `PersonDNA.load(path)` reads what `.save(out)` wrote. `who` follows the same
  id / exact / substring rule as the CLI.
  - `.show(who, role=None) -> list[dict]`
  - `.similar(who, role=None, k=10, same_role=True) -> list[dict]`
  - `.rank(role, by="lift", min_credits=5, k=20) -> list[dict]`
  - `.profiles` (`Profiles`, the matrices), `.titles` (`TitleDNA`), `.kindred`,
    `.build_id`.
- `Config` fields and defaults:

| Field | Default | Meaning |
|---|---|---|
| `min_credits` | `3` | Credits in a role needed for a profile row |
| `confident_credits` | `5` | From this many credits a profile is `confident` |
| `shrink` | `3.0` | Pseudo-credits pulling `score` toward the role mean |
| `prior_votes` | `150.0` | Pseudo-votes in the per-title Bayesian rating |
| `n_topics` | `32` | NMF topics over the keywords |
| `collab_dim` | `64` | SVD dimension of the person x title graph |
| `topic_min_df`, `topic_max_df` | `3`, `0.15` | Keyword document-frequency bounds |
| `seed` | `0` | Random seed for NMF and SVD |
| `block_weights` | defaults below | Weight of each block in person-to-person similarity |

`block_weights` defaults: `genre` 0.2, `topic` 0.25, `tone` 0.1, `style` 0.2,
`overview` 0.15, `collab` 0.1.

Other exports: `Catalog`, `Credit`, `Title`, `TitleDNA`, `Profiles`, `build_profiles`,
`build_title_dna`, `describe` (the dict `show` prints) and `LAYER` (the cre layer
object, imported lazily).
