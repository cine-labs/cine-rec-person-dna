"""Catalog sources: TMDB JSON payloads, and the cre Postgres mirror.

1. ``load_jsonl(path)`` — TMDB detail payloads fetched with
   ``append_to_response=credits,keywords`` (tv: ``aggregate_credits``
   too). Reads the cre demo format (``{"medium", "payload",
   "embedding_minilm"}``), the ``fetch`` command's output, or bare
   payloads with a ``media_type`` field. ``.gz`` is fine.

2. ``load_postgres(dsn)`` — reads the tables cre already has
   (tmdb_media, tmdb_cast, tmdb_crew, genres, keywords, the embedding
   column). With cre's default ingest that is 5 cast and 5 crew jobs per
   title; the profiles still work, they just see less of each person.
   Table names go through cre's own registry when cre is importable, so
   ``CINE_REC_SCHEMA_MAP`` applies here too.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional, Union

from .catalog import DEFAULT_CAST_DEPTH, Catalog, Title, as_vec, year_of

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# TMDB payloads
# ---------------------------------------------------------------------------

def is_gzip(path: PathLike) -> bool:
    """By content, not by name: ``fetch`` always writes gzip, whatever
    the ``--out`` file is called."""
    with open(path, "rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _open(path: PathLike):
    if is_gzip(path):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def iter_jsonl(path: PathLike) -> Iterator[Dict[str, Any]]:
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _unwrap(rec: Dict[str, Any]) -> tuple[Optional[str], Dict[str, Any], Any]:
    """-> (media_type, payload, overview embedding or None)."""
    if "payload" in rec:
        media = rec.get("medium") or rec.get("media_type")
        emb = None
        for k, v in rec.items():
            if k.startswith("embedding") and isinstance(v, list):
                emb = v
                break
        return media, rec["payload"], emb
    media = rec.get("media_type") or ("tv" if "first_air_date" in rec else "movie")
    return media, rec, rec.get("embedding")


def _keywords(p: Dict[str, Any]) -> list[str]:
    kw = p.get("keywords") or {}
    if isinstance(kw, dict):
        items = kw.get("keywords") or kw.get("results") or []
    else:
        items = kw
    return [str(k["name"]).strip().lower() for k in items if k.get("name")]


def add_payload(cat: Catalog, media: str, p: Dict[str, Any], emb: Any = None,
                cast_depth: int = DEFAULT_CAST_DEPTH) -> bool:
    if not p.get("id") or p.get("adult"):
        return False
    tid = int(p["id"])
    key = (tid, "tv" if media == "tv" else "movie")
    if key[1] == "movie":
        runtime = p.get("runtime") or None
        year = year_of(p.get("release_date"))
        coll = (p.get("belongs_to_collection") or {}).get("id")
        title = p.get("title") or p.get("original_title") or ""
    else:
        ert = p.get("episode_run_time") or []
        runtime = int(ert[0]) if ert else None
        year = year_of(p.get("first_air_date"))
        coll = None
        title = p.get("name") or p.get("original_name") or ""
    cat.add_title(Title(
        key=key,
        title=title,
        genres=[g["name"] for g in p.get("genres") or [] if g.get("name")],
        keywords=_keywords(p),
        vote_average=float(p.get("vote_average") or 0.0),
        vote_count=int(p.get("vote_count") or 0),
        popularity=float(p.get("popularity") or 0.0),
        runtime=int(runtime) if runtime else None,
        year=year,
        language=p.get("original_language"),
        collection_id=int(coll) if coll else None,
        budget=int(p["budget"]) if p.get("budget") else None,
        overview_vec=as_vec(emb),
    ))

    # tv: aggregate_credits spans every season; plain credits is only
    # the latest one. Prefer the aggregate when it was fetched.
    agg = p.get("aggregate_credits")
    if agg:
        for c in agg.get("cast") or []:
            if c.get("id") is not None and c.get("order") is not None:
                cat.add_cast(key, int(c["id"]), c.get("name") or "", int(c["order"]),
                             cast_depth)
        for c in agg.get("crew") or []:
            for j in c.get("jobs") or []:
                cat.add_crew(key, int(c["id"]), c.get("name") or "", j.get("job") or "")
    else:
        credits = p.get("credits") or {}
        for c in credits.get("cast") or []:
            if c.get("id") is not None and c.get("order") is not None:
                cat.add_cast(key, int(c["id"]), c.get("name") or "", int(c["order"]),
                             cast_depth)
        for c in credits.get("crew") or []:
            if c.get("id") is not None:
                cat.add_crew(key, int(c["id"]), c.get("name") or "", c.get("job") or "")
    for c in p.get("created_by") or []:
        if c.get("id") is not None:
            cat.add_crew(key, int(c["id"]), c.get("name") or "", "Creator")
    return True


def load_jsonl(paths: Union[PathLike, Iterable[PathLike]],
               cast_depth: int = DEFAULT_CAST_DEPTH) -> Catalog:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    cat = Catalog()
    for path in paths:
        for rec in iter_jsonl(path):
            media, payload, emb = _unwrap(rec)
            add_payload(cat, media or "movie", payload, emb, cast_depth)
    return cat.finalize()


# ---------------------------------------------------------------------------
# cre Postgres mirror
# ---------------------------------------------------------------------------

def _table(logical: str) -> str:
    """cre's physical name for a logical table. A broken table map in
    cre's config raises here instead of silently reading the default
    table names."""
    from cine_rec_engine import tables

    return tables.name(logical)


def _sql(template: str) -> str:
    import re
    return re.sub(r"\{t_([a-z_]+)\}", lambda m: _table(m.group(1)), template)


TITLES_SQL = """
    SELECT m.id, m.media_type, m.title, m.original_language,
           m.vote_average::float AS vote_average, m.vote_count::int AS vote_count,
           m.popularity::float AS popularity, m.collection_id,
           EXTRACT(YEAR FROM COALESCE(m.release_date, m.first_air_date))::int AS year,
           {runtime} AS runtime, {budget} AS budget
    FROM {t_tmdb_media} m
    LEFT JOIN {t_tmdb_movies} mv ON m.media_type = 'movie' AND mv.id = m.id
    WHERE NOT m.adult
"""


async def _movie_column(conn: Any, column: str) -> str:
    """Where ``runtime`` / ``budget`` live: cre keeps them on ``tmdb_movies``,
    but a deployment whose ``tmdb_movies`` is a view over ``tmdb_media`` may
    leave them off it. Both are optional, so a catalog with neither reads
    them as NULL instead of failing."""
    import asyncpg

    for alias, table in (("mv", "tmdb_movies"), ("m", "tmdb_media")):
        try:
            await conn.fetch(_sql(f"SELECT {column} FROM {{t_{table}}} LIMIT 0"))
            return f"{alias}.{column}"
        except asyncpg.UndefinedColumnError:
            continue
    return "NULL::bigint"
GENRES_SQL = """
    SELECT mg.media_id, mg.media_type, g.name
    FROM {t_tmdb_media_genres} mg JOIN {t_tmdb_genres} g ON g.id = mg.genre_id
"""
KEYWORDS_SQL = """
    SELECT mk.media_id, mk.media_type, lower(k.name) AS name
    FROM {t_tmdb_media_keywords} mk JOIN {t_tmdb_keywords} k ON k.id = mk.keyword_id
"""
CAST_SQL = """
    SELECT c.media_id, c.media_type, c.person_id, c.cast_order, p.name
    FROM {t_tmdb_cast} c JOIN {t_tmdb_people} p ON p.id = c.person_id
"""
CREW_SQL = """
    SELECT c.media_id, c.media_type, c.person_id, c.job, p.name
    FROM {t_tmdb_crew} c JOIN {t_tmdb_people} p ON p.id = c.person_id
"""
EMB_SQL = """
    SELECT id, 'movie' AS media_type, {col}::text AS v FROM {t_tmdb_movies} WHERE {col} IS NOT NULL
    UNION ALL
    SELECT id, 'tv', {col}::text FROM {t_tmdb_tv} WHERE {col} IS NOT NULL
"""


async def load_postgres(dsn_or_pool: Any, embedding_column: Optional[str] = None,
                        cast_depth: int = DEFAULT_CAST_DEPTH) -> Catalog:
    """Read cre's catalog. ``embedding_column`` defaults to
    ``CINE_REC_EMBEDDING_COLUMN`` or ``embedding_minilm``; a missing
    column just means no overview centroid (degrade, never fail).
    """
    import asyncpg

    own = isinstance(dsn_or_pool, str)
    conn = await asyncpg.connect(dsn_or_pool) if own else await dsn_or_pool.acquire()
    try:
        cat = Catalog()
        titles_sql = TITLES_SQL.replace("{runtime}", await _movie_column(conn, "runtime"))
        titles_sql = titles_sql.replace("{budget}", await _movie_column(conn, "budget"))
        for r in await conn.fetch(_sql(titles_sql)):
            key = (int(r["id"]), r["media_type"])
            cat.add_title(Title(
                key=key, title=r["title"] or "",
                vote_average=float(r["vote_average"] or 0.0),
                vote_count=int(r["vote_count"] or 0),
                popularity=float(r["popularity"] or 0.0),
                runtime=r["runtime"], year=r["year"], language=r["original_language"],
                collection_id=r["collection_id"],
                budget=int(r["budget"]) if r["budget"] else None,
            ))
        for r in await conn.fetch(_sql(GENRES_SQL)):
            t = cat.titles.get((int(r["media_id"]), r["media_type"]))
            if t is not None:
                t.genres.append(r["name"])
        for r in await conn.fetch(_sql(KEYWORDS_SQL)):
            t = cat.titles.get((int(r["media_id"]), r["media_type"]))
            if t is not None:
                t.keywords.append(r["name"])
        for r in await conn.fetch(_sql(CAST_SQL)):
            cat.add_cast((int(r["media_id"]), r["media_type"]), int(r["person_id"]),
                         r["name"], int(r["cast_order"]), cast_depth)
        for r in await conn.fetch(_sql(CREW_SQL)):
            cat.add_crew((int(r["media_id"]), r["media_type"]), int(r["person_id"]),
                         r["name"], r["job"])
        col = embedding_column or os.getenv("CINE_REC_EMBEDDING_COLUMN") or "embedding_minilm"
        if col.replace("_", "").isalnum():
            try:
                q = _sql(EMB_SQL.replace("{col}", col))
                for r in await conn.fetch(q):
                    t = cat.titles.get((int(r["id"]), r["media_type"]))
                    if t is not None:
                        t.overview_vec = as_vec(r["v"])
            except (asyncpg.UndefinedColumnError, asyncpg.UndefinedTableError):
                pass
        return cat.finalize()
    finally:
        if own:
            await conn.close()
        else:
            await dsn_or_pool.release(conn)
