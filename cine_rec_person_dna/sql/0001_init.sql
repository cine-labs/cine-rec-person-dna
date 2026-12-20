-- person_dna storage. Everything lives in its own schema so the layer
-- never writes to cre's catalog or user tables (the one exception is the
-- optional embedding_crew column, written only by `person-dna build
-- --embedding-column`). Plain real[] everywhere: no pgvector needed here.

CREATE SCHEMA IF NOT EXISTS ext_person_dna;

-- one row per (person, role) with enough credits to say something
CREATE TABLE IF NOT EXISTS ext_person_dna.person_profile (
    person_id    bigint  NOT NULL,
    role         text    NOT NULL,        -- director | actor | writer | dp | composer | editor | ...
    name         text,
    n_credits    integer NOT NULL,
    first_year   integer,
    last_year    integer,
    quality      real[]  NOT NULL,        -- QUALITY_FIELDS order, see meta
    versatility  real,
    genre_vec    real[]  NOT NULL,        -- TF-IDF over meta.genre_names
    topic_vec    real[]  NOT NULL,        -- over ext_person_dna.topic_terms
    style_vec    real[]  NOT NULL,        -- STYLE_AXES, z-scored within role
    overview_vec real[],
    collab_vec   real[]  NOT NULL,
    summary      jsonb   NOT NULL,        -- the readable profile (describe())
    PRIMARY KEY (person_id, role)
);
CREATE INDEX IF NOT EXISTS person_profile_role_idx
    ON ext_person_dna.person_profile (role, n_credits DESC);

-- per-title fold of the profiles: the only thing the request path reads
CREATE TABLE IF NOT EXISTS ext_person_dna.title_dna (
    media_id       bigint NOT NULL,
    media_type     text   NOT NULL CHECK (media_type IN ('movie', 'tv')),
    director_vec   real[],
    director_style real[],
    cast_vec       real[],
    crew_vec       real[],
    collab_vec     real[],
    dir_overview   real[],
    lead_ids       bigint[],
    PRIMARY KEY (media_id, media_type)
);

CREATE TABLE IF NOT EXISTS ext_person_dna.topic_terms (
    topic_id integer NOT NULL,
    term     text    NOT NULL,
    weight   real    NOT NULL,
    PRIMARY KEY (topic_id, term)
);

-- precomputed nearest directors (the kindred_directors recall channel)
CREATE TABLE IF NOT EXISTS ext_person_dna.kindred (
    person_id   bigint  NOT NULL,
    role        text    NOT NULL,
    neighbor_id bigint  NOT NULL,
    similarity  real    NOT NULL,
    rank        integer NOT NULL,
    PRIMARY KEY (person_id, role, rank)
);

CREATE TABLE IF NOT EXISTS ext_person_dna.meta (
    key   text PRIMARY KEY,
    value jsonb NOT NULL
);
