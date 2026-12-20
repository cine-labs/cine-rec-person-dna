# How a profile is computed

Every number in a profile comes from one of two places: a per-title signal
(`titles.py`), averaged over the person's credits (`profiles.py`). This page walks
through both, in the order the build runs them.

- [Credits and weights](#credits-and-weights)
- [Per-title signals](#per-title-signals)
- [Quality](#quality)
- [Genre](#genre)
- [Topic](#topic)
- [Tone](#tone)
- [Style axes](#style-axes)
- [Collaboration](#collaboration)
- [Overview centroid](#overview-centroid)
- [Person ↔ person similarity](#person--person-similarity)
- [Title DNA](#title-dna)

## Credits and weights

A profile is one row per **(person, role)** with at least `min_credits` (3)
credits in that role. TMDB jobs map to roles:

| Role | TMDB jobs |
|---|---|
| `director` | Director, Creator (a tv showrunner is the closest tv analogue) |
| `writer` | Writer, Screenplay, Teleplay, Story, Novel, Original Story |
| `dp` | Director of Photography |
| `composer` | Original Music Composer, Music |
| `editor` | Editor |
| `producer` | Producer |
| `casting` | Casting |
| `designer` | Production Design |
| `actor` | cast, the first 15 billed |

Other jobs are dropped. A writer credited for both Screenplay and Story on one film
is one writer credit; an actor in two parts keeps the higher billing.

Every average below is weighted by the credit:

```
w = 1 / (1 + cast_order)    for actors   (lead 1.0, second 0.5, fifth 0.2 ...)
w = 1                       for crew
```

so a lead role says more about an actor than a cameo does.

## Per-title signals

**Rating.** TMDB's `vote_average` is noisy for titles with few votes, so each title
gets a Bayesian rating first:

```
q = (votes · avg + m · C) / (votes + m)      m = prior_votes = 150
```

`C` is the catalog mean, weighted by `log(1 + votes)`. A 9.5 on 12 votes ends up
near the catalog mean; a 9.0 on 20,000 votes stays a 9.0.

**Lift.** The rating minus what a title's genres, decade and medium predict. The
prediction is a ridge regression (`alpha = 3`) on one-hot genres + decade + a tv flag,
weighted by `log(1 + votes)`. What is left over is quality that genre and era do not
explain: a horror film at 7.4 is worth more than a documentary at 7.4.

**Flags for the style axes**: whether the title has a dark / light / youth genre,
belongs to a TMDB collection, is tv, is not in English, plus its runtime and budget
relative to its peers (see [Style axes](#style-axes)).

**Topic vector**: its weights over the keyword topics (see [Topic](#topic)).

## Quality

| Field | Definition |
|---|---|
| `score` | credit-weighted mean of `q`, shrunk toward the role mean with `shrink` (3) pseudo-credits: `(Σw·mean + 3·μ_role) / (Σw + 3)` |
| `lift` | `Σw·lift / (Σw + 3)`: the same shrinkage, toward 0 |
| `spread` | weighted standard deviation of `q` over their titles, in TMDB points |
| `consistency` | `exp(-spread / σ_catalog)`: 1 when every title lands on their mean |
| `trajectory` | weighted slope of `q` over release year, per decade, multiplied by `n / (n + 3)`. 0 unless there are 4+ dated credits spanning 6+ years |
| `reach` | z-score, within the role, of the mean `log(1 + votes)`: how widely seen their work is |
| `niche` | `z(score) − z(reach)` within the role. Positive: rated above its fame. Negative: crowd-pleaser |
| `hit_rate` | credit-weighted share of their titles in the catalog's top 20% by `q` |

Shrinkage is what keeps three 9.5s on 12 votes each from outranking a 30-film
career: the per-title prior pulls the 9.5s down, and the per-person prior pulls a
three-credit average toward the role mean.

All z-scores are computed **within the role** (actors against actors, composers
against composers) and clipped to ±4.

## Genre

Each title spreads one unit of mass equally over its genres (TMDB tv genres such as
"Sci-Fi & Fantasy" are split into their movie equivalents first). A person's genre
vector is their credit-weighted mass per genre:

- **For similarity**: the mass is multiplied by a smoothed IDF,
  `log((1 + T) / (1 + df)) + 1`, and L2-normalised, so rare genres (Western,
  History) carry more signal than Drama.
- **For reading**: the plain share (`Thriller 18%`) and its ratio to the catalog's
  share (`x2.7 vs catalog`). The four genres shown are the top four by TF-IDF.
- **`versatility`**: the entropy of the shares divided by `log(#genres)`. 0 means one
  genre, 1 means spread evenly across all of them.

## Topic

Themes come from TMDB keywords, after removing two kinds of noise:

1. **Meta tags** that describe the production, not the story: "based on novel or
   book", "sequel", "duringcreditsstinger", "woman director"... (the same stopword
   list cre's scoring uses).
2. **Mood tags** ("amused", "suspenseful", "admiring"...). Mixed into topics they
   produce themes like "excited, exhilarated, spaghetti western", so they get their
   own [tone](#tone) profile instead.

Keywords that appear on fewer than `topic_min_df` (3) titles or more than
`topic_max_df` (15%) of them are dropped. The title × keyword matrix is weighted with
sublinear TF-IDF and factorised with NMF into
`k = min(n_topics, |vocabulary| / 8, titles / 10)` topics (32 at most). Each title's
topic row is L2-normalised.

A person's topic vector is the credit-weighted mean over their titles that have
keywords, L2-normalised. The **themes** shown are their top three topics with weight
above 0.15, each labelled by its three strongest keywords.

Labels belong to the topic, not to the person: a director whose films share the
"superhero" topic with the MCU will show that topic's MCU-heavy label. On a small
catalog some topics are mixed; see [Known limits](../README.md#known-limits).

## Tone

TMDB's mood tags (78 of them, from "absurd" to "wistful") form a separate
person × tone profile. Tags are recent on TMDB and many older titles have none, so
the share is computed only over tagged titles and shrunk with two untagged
pseudo-titles:

```
tone_share = tagged mass with this tone / (tagged mass + 2)
```

One tagged title is a hint, not 100%. A tone is shown when its share is at least 20%
and at least 1.2× the catalog's.

## Style axes

Eleven numbers that describe what kind of work someone does, independent of how
good it is. Each is a credit-weighted mean over their titles, then **z-scored within
the role**: `dark +1.8` means "much darker than other directors", not "dark".

| Axis | Per-title value |
|---|---|
| `dark` | has a Horror, Thriller, Mystery or Crime genre |
| `light` | has a Comedy, Family, Music, Romance, Soap, Kids or Animation genre |
| `youth` | has a Kids, Family, Animation or Soap genre |
| `franchise` | belongs to a TMDB collection |
| `tv` | is a tv title |
| `non_english` | original language is not English |
| `runtime` | runtime z-score within each of its genres, averaged (movies only) |
| `budget` | log budget z-score within its decade (movies with a known budget) |
| `era` | release year |
| `focus` | how consistently they return to the same topics (below) |
| `loyalty` | share of their titles made with a repeat collaborator (below) |

When cre is installed, the dark / light / youth genre sets are imported from
`cine_rec_engine.scoring`, so "dark" means the same thing in both packages.

**Focus.** The resultant length `r` of a person's mean topic vector says how aligned
their titles' topics are. On its own it punishes long careers: `n` random directions
have a resultant length of about `1/√n`. The correction uses the effective number of
titles `n_eff = (Σw)² / Σw²`:

```
focus = sqrt( clip( (n_eff · r² − 1) / (n_eff − 1), 0, 1 ) )
```

so 30 films on 30 unrelated topics score near 0, and 30 films on one topic near 1.

## Collaboration

**Circle.** Two people are repeat collaborators when they share 2+ titles in any
role. The profile keeps the top 12 and shows 6, with the count of shared titles.
Counts are per person across all their roles, which is why Miyazaki's editor can show
7 shared titles against his 6 directing credits.

**Loyalty** is the share of a person's titles made with at least one repeat
collaborator.

**Collab vector.** Everyone credited in the catalog forms a person × title incidence
matrix. Each title column is scaled by `1 / √(#people credited)`, because a film with
200 credits says less about who works with whom than a two-hander. A truncated SVD
(`collab_dim` = 64) embeds every person; people who keep working with the same circle
land close together, even if they never worked with each other directly.

## Overview centroid

When the catalog carries overview embeddings (cre's `embedding_minilm` column, or
the `embedding_minilm` field in the demo dump), each person gets the mean of their
titles' L2-normalised embeddings: a rough "what their films are about" in the same
space cre's KNN uses.

## Person ↔ person similarity

`similar` and the kindred-directors table compare two profiles block by block:

```
sim(a, b) = Σ_blocks w_b · cos(a_b, b_b) / Σ_blocks w_b
```

with `block_weights` genre .2, topic .25, tone .1, style .2, overview .15, collab .1.
The style block is the z-vector L2-normalised. A block that is empty on either side
(no keywords, no tone tags, no embeddings) **drops out of that pair's mean** instead
of counting as 0, so a director with no tagged titles is not penalised against one who
has them.

`similar` prints the per-block cosines next to the total, so every match can be
explained.

**Kindred directors.** At build time, every director's ten most similar directors
(similarity > 0) are stored. The `kindred_directors` recall channel reads them in one
query; nothing is searched at request time.

## Title DNA

The engine compares titles, not people, so profiles are folded back onto each title.
A person's **taste vector** concatenates three unit blocks scaled by the square root
of their weight:

```
taste = [ genre · √0.35 , topic · √0.40 , style · √0.25 ]
```

Each title then gets one vector per side:

| Side | Built from |
|---|---|
| `director` | mean taste of its directors (or creators) |
| `director_style` | mean raw style z-scores of its directors |
| `cast` | taste of its profiled cast, weighted by billing |
| `crew` | mean taste of its writers, DP, composer and editor |
| `collab` | collab vectors of everyone profiled on it, weighted by credit |
| `dir_overview` | overview centroid of its directors |
| `lead_ids` | its first three billed actors |

**The embedding.** `embedding()` concatenates the four main sides, each
L2-normalised and scaled by `√weight` (director .35, cast .25, crew .2, collab .2),
then normalises the result. Because each side is a unit vector scaled by `√w`, the
cosine of two such vectors is the weighted mean of the per-side cosines. That is what
lets the whole thing live in one plain pgvector column, `embedding_crew`, that cre's
existing KNN and cosine code use as just another space. Its size is
`3 × taste_dim + collab_dim` (259 on the demo catalog).

A title with nobody profiled (a debut director, an unknown cast) has no DNA: its
column is NULL and KNN skips it.
