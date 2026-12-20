"""Write a build into Postgres (schema ``ext_person_dna``).

A build replaces the previous one in a single transaction: readers see
either the old profiles or the new ones, never half of each. The new
``build_id`` lands in ``meta`` last, which is what ``cache_token()``
returns, so cached recommendations computed on the old data expire.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from .build import PersonDNA
from .profiles import QUALITY_FIELDS, STYLE_AXES, describe

SQL_DIR = Path(__file__).parent / "sql"
SCHEMA = "ext_person_dna"


def migrations() -> List[tuple]:
    return [(p.stem, p.read_text()) for p in sorted(SQL_DIR.glob("*.sql"))]


async def migrate(conn) -> List[str]:
    await conn.execute(
        "CREATE TABLE IF NOT EXISTS public.cine_rec_layer_migrations ("
        " layer text NOT NULL, migration_id text NOT NULL, checksum text NOT NULL,"
        " applied_at timestamptz NOT NULL DEFAULT now(),"
        " PRIMARY KEY (layer, migration_id))")
    import hashlib

    done = {r["migration_id"]: r["checksum"] for r in await conn.fetch(
        "SELECT migration_id, checksum FROM public.cine_rec_layer_migrations"
        " WHERE layer = 'person_dna'")}
    applied = []
    for mid, sql in migrations():
        sha = hashlib.sha256(sql.encode()).hexdigest()
        if mid in done:
            if done[mid] != sha:
                raise RuntimeError(f"person_dna migration {mid} changed after it was applied")
            continue
        async with conn.transaction():
            await conn.execute(sql)
            await conn.execute(
                "INSERT INTO public.cine_rec_layer_migrations (layer, migration_id, checksum)"
                " VALUES ('person_dna', $1, $2)", mid, sha)
        applied.append(mid)
    return applied


def _arr(v: Optional[np.ndarray]) -> Optional[list]:
    if v is None:
        return None
    v = np.asarray(v, dtype=float)
    if not np.any(v):
        return None
    return [float(x) for x in np.nan_to_num(v)]


async def write_build(conn, dna: PersonDNA) -> dict:
    p, t = dna.profiles, dna.titles
    prof_rows = []
    for i, (pid, role) in enumerate(p.people):
        prof_rows.append((
            pid, role, p.names.get(pid), int(p.n_credits[i]),
            None if np.isnan(p.first_year[i]) else int(p.first_year[i]),
            None if np.isnan(p.last_year[i]) else int(p.last_year[i]),
            [float(np.nan_to_num(p.quality[f][i])) for f in QUALITY_FIELDS],
            float(p.versatility[i]),
            [float(x) for x in p.genre[i]], [float(x) for x in p.topic[i]],
            [float(x) for x in p.style[i]],
            _arr(p.overview[i]) if p.overview is not None else None,
            [float(x) for x in p.collab[i]],
            json.dumps(describe(p, i), ensure_ascii=False),
        ))
    title_rows = []
    for i, (mid, mt) in enumerate(t.keys):
        row = (mid, mt, _arr(t.director[i]),
               _arr(t.director_style[i]) if np.any(t.director[i]) else None,
               _arr(t.cast[i]), _arr(t.crew[i]), _arr(t.collab[i]),
               _arr(t.dir_overview[i]) if t.dir_overview is not None else None,
               t.lead_ids[i] or None)
        if any(x is not None for x in row[2:]):
            title_rows.append(row)
    term_rows = [(k, term, float(w)) for k, terms in enumerate(p.topic_terms)
                 for term, w in terms]
    kin_rows = []
    for i, items in dna.kindred.items():
        pid, role = p.people[i]
        for rank, (j, s) in enumerate(items, 1):
            kin_rows.append((pid, role, p.people[j][0], float(s), rank))
    meta = {
        "build_id": dna.build_id,
        "quality_fields": list(QUALITY_FIELDS), "style_axes": list(STYLE_AXES),
        "genre_names": p.genre_names,
        "taste_dim": int(t.director.shape[1]), "collab_dim": int(t.collab.shape[1]),
    }

    async with conn.transaction():
        await conn.execute(f"TRUNCATE {SCHEMA}.person_profile, {SCHEMA}.title_dna,"
                           f" {SCHEMA}.topic_terms, {SCHEMA}.kindred")
        await conn.copy_records_to_table("person_profile", schema_name=SCHEMA,
                                         records=prof_rows)
        await conn.copy_records_to_table("title_dna", schema_name=SCHEMA, records=title_rows)
        await conn.copy_records_to_table("topic_terms", schema_name=SCHEMA, records=term_rows)
        await conn.copy_records_to_table("kindred", schema_name=SCHEMA, records=kin_rows)
        for k, v in meta.items():
            await conn.execute(
                f"INSERT INTO {SCHEMA}.meta (key, value) VALUES ($1, $2::jsonb)"
                " ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                k, json.dumps(v))
    return {"profiles": len(prof_rows), "titles": len(title_rows),
            "topic_terms": len(term_rows), "kindred": len(kin_rows)}


# ---------------------------------------------------------------------------
# the "works today" path: one vector column cre already knows how to use
# ---------------------------------------------------------------------------

async def _has_pgvector(conn) -> bool:
    return bool(await conn.fetchval(
        "SELECT 1 FROM pg_extension WHERE extname = 'vector'"))


async def write_embedding(conn, dna: PersonDNA, column: str = "embedding_crew",
                          weights: Optional[dict] = None) -> dict:
    """Write the title DNA as a pgvector column on tmdb_movies / tmdb_tv.

    That is the same place cre keeps its overview embeddings, so after
    registering the space (``cre_compat.register_space``) cre's KNN
    recall and cosine feature use it like any other model — no engine
    change. Rebuilding with a different dimension recreates the column.
    """
    if not column.replace("_", "").isalnum():
        raise ValueError(f"bad column name {column!r}")
    if not await _has_pgvector(conn):
        raise RuntimeError("pgvector is not installed in this database")
    from .sources import _table

    E, has = dna.titles.embedding(weights)
    dim = int(E.shape[1])
    counts = {}
    for media, logical in (("movie", "tmdb_movies"), ("tv", "tmdb_tv")):
        table = _table(logical)
        cur = await conn.fetchval(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid = $1::regclass"
            " AND attname = $2 AND NOT attisdropped", table, column)
        async with conn.transaction():
            if cur is not None and cur != dim:
                await conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
            await conn.execute(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} vector({dim})")
            await conn.execute(f"UPDATE {table} SET {column} = NULL WHERE {column} IS NOT NULL")
            ids, vecs = [], []
            for i, (mid, mt) in enumerate(dna.titles.keys):
                if mt == media and has[i]:
                    ids.append(mid)
                    vecs.append("[" + ",".join(f"{x:.6f}" for x in E[i]) + "]")
            if ids:
                await conn.execute(
                    f"UPDATE {table} t SET {column} = v.vec::vector"
                    f" FROM unnest($1::bigint[], $2::text[]) AS v(id, vec)"
                    f" WHERE t.id = v.id", ids, vecs)
        counts[media] = len(ids)
    return {"column": column, "dim": dim, **counts}


async def read_title_dna(pool_or_conn: Any, keys) -> dict:
    """{(id, media_type): row dict} for the request path and for tests."""
    ids = [int(k[0]) for k in keys]
    types = [k[1] for k in keys]
    rows = await pool_or_conn.fetch(
        f"SELECT d.* FROM {SCHEMA}.title_dna d"
        " JOIN unnest($1::bigint[], $2::text[]) AS k(id, mt)"
        " ON d.media_id = k.id AND d.media_type = k.mt", ids, types)
    return {(int(r["media_id"]), r["media_type"]): dict(r) for r in rows}
