"""Write a build into Postgres (schema ``ext_person_dna``).

A build replaces the previous one in a single transaction: readers see
either the old profiles or the new ones, never half of each. The new
``build_id`` lands in ``meta`` last, which is what ``cache_token()``
returns, so cached recommendations computed on the old data expire.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, List, Mapping, Optional

import numpy as np

from .build import PersonDNA
from .profiles import QUALITY_FIELDS, STYLE_AXES, describe

SQL_DIR = Path(__file__).parent / "sql"
SCHEMA = "ext_person_dna"
#: The parts of a title's packed DNA, in order. ``dir_overview`` (384-d,
#: often absent) travels apart so a missing one costs nothing.
DNA_PARTS = ("director_vec", "director_style", "cast_vec", "crew_vec", "collab_vec")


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
    widths = [int(t.director.shape[1]), int(t.director_style.shape[1]), int(t.cast.shape[1]),
              int(t.crew.shape[1]), int(t.collab.shape[1])]
    for i, (mid, mt) in enumerate(t.keys):
        row = (mid, mt, _arr(t.director[i]),
               _arr(t.director_style[i]) if np.any(t.director[i]) else None,
               _arr(t.cast[i]), _arr(t.crew[i]), _arr(t.collab[i]),
               _arr(t.dir_overview[i]) if t.dir_overview is not None else None,
               t.lead_ids[i] or None)
        if any(x is not None for x in row[2:]):
            packed, dims = pack_parts(dict(zip(DNA_PARTS, row[2:7])), widths)
            title_rows.append(row + (packed, dims, _f4(row[7])))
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


_ELEM = {700: ">f4", 701: ">f8"}  # real, double precision


def unsend_real(raw: Optional[bytes]) -> Optional[np.ndarray]:
    """A 1-D ``real[]`` (or ``float8[]``) in Postgres' binary array form,
    as ``array_send`` returns it, to float32."""
    if raw is None:
        return None
    ndim, has_null, oid = np.frombuffer(raw, ">i4", count=3)
    if ndim == 0:
        return np.zeros(0, np.float32)
    if ndim != 1 or int(oid) not in _ELEM:
        raise ValueError(f"not a 1-D real array (ndim {ndim}, element oid {oid})")
    n = int(np.frombuffer(raw, ">i4", count=1, offset=12)[0])
    elem = _ELEM[int(oid)]
    if not has_null:
        rec = np.frombuffer(raw, [("len", ">i4"), ("v", elem)], count=n, offset=20)
        return rec["v"].astype(np.float32)
    out, pos, size = np.zeros(n, np.float32), 20, np.dtype(elem).itemsize
    for i in range(n):  # a NULL element has length -1 and no bytes; it reads as 0
        length = int(np.frombuffer(raw, ">i4", count=1, offset=pos)[0])
        pos += 4
        if length >= 0:
            out[i] = np.frombuffer(raw, elem, count=1, offset=pos)[0]
            pos += size
    return out


def unsend_column(raws: List[Optional[bytes]]) -> Optional[np.ndarray]:
    """Many ``array_send`` values of one column to a (rows, dim) float32
    matrix, zeros where a row has none; None when no row has one.

    The common case — every array 1-D, the same length, no NULL element —
    is a single ``frombuffer`` over all rows; anything else goes row by row."""
    idx = [i for i, r in enumerate(raws) if r is not None]
    if not idx:
        return None
    first = raws[idx[0]]
    vals = None
    if len(first) >= 20 and all(len(raws[i]) == len(first) for i in idx):
        oid = int.from_bytes(first[8:12], "big")
        n = int.from_bytes(first[12:16], "big")
        elem = _ELEM.get(oid)
        if elem and len(first) == 20 + n * (4 + np.dtype(elem).itemsize):
            dt = np.dtype([("hdr", ">i4", 5), ("el", [("len", ">i4"), ("v", elem)], n)])
            rec = np.frombuffer(b"".join(raws[i] for i in idx), dt)
            hdr = rec["hdr"]
            if ((hdr[:, 0] == 1) & (hdr[:, 1] == 0) & (hdr[:, 2] == oid)
                    & (hdr[:, 3] == n)).all() and (rec["el"]["len"] == 4 if elem == ">f4"
                                                  else rec["el"]["len"] == 8).all():
                vals = rec["el"]["v"].astype(np.float32)
    if vals is None:
        rows = [unsend_real(raws[i]) for i in idx]
        dim = max(len(r) for r in rows)
        vals = np.zeros((len(rows), dim), np.float32)
        for j, r in enumerate(rows):
            vals[j, :len(r)] = r
    out = np.zeros((len(raws), vals.shape[1]), np.float32)
    out[idx] = vals
    return out


def _f4(v: Any) -> Optional[bytes]:
    return None if v is None else np.ascontiguousarray(v, "<f4").tobytes()


def _b64(raw: Optional[bytes]) -> Optional[str]:
    return None if raw is None else base64.b64encode(raw).decode("ascii")


def pack_parts(parts: Mapping[str, Any], dims: Optional[List[int]] = None) -> tuple:
    """(bytes, dims): the DNA parts end to end as little-endian float32, a
    missing part as zeros, which every feature already reads as "none";
    bytes is None when every part is missing. With ``dims`` (a build's
    widths) every title has the same layout, so the features read all of
    them as one matrix."""
    vecs = [None if parts.get(p) is None else np.asarray(parts[p], np.float32)
            for p in DNA_PARTS]
    if all(v is None for v in vecs):
        return None, list(dims) if dims else [0] * len(DNA_PARTS)
    if dims is None:
        dims = [0 if v is None else len(v) for v in vecs]
    out = [np.zeros(d, np.float32) if v is None else v for v, d in zip(vecs, dims)]
    if any(len(v) != d for v, d in zip(out, dims)):
        raise ValueError(f"part widths {[len(v) for v in out]} are not {list(dims)}")
    return np.concatenate(out).astype("<f4").tobytes(), list(dims)


def pack_ext(parts: Mapping[str, Any], dir_overview: Any = None,
             lead_ids: Any = None, dims: Optional[List[int]] = None) -> dict:
    """One title's ``ext["person_dna"]``: the packed DNA as one base64
    string, ``dims``, the overview apart, the lead actors.

    JSON, which is what cre accepts from an Enricher and keeps in its
    cache; one string per title keeps both cre's check and the decoding
    cheap."""
    packed, dims = pack_parts(parts, dims)
    return {"dna": _b64(packed), "dims": dims, "dir_overview": _b64(_f4(dir_overview)),
            "lead_ids": None if lead_ids is None else [int(x) for x in lead_ids]}


def unpack_dna(ext: Mapping[str, Any]) -> dict:
    """The inverse of ``pack_ext``: {part: float32 vector or None}."""
    out: dict = {p: None for p in DNA_PARTS}
    if ext.get("dna"):
        flat = np.frombuffer(base64.b64decode(ext["dna"]), "<f4")
        pos = 0
        for p, d in zip(DNA_PARTS, ext["dims"]):
            if d:
                out[p] = flat[pos:pos + d]
            pos += d
    ov = ext.get("dir_overview")
    out["dir_overview"] = None if ov is None else np.frombuffer(base64.b64decode(ov), "<f4")
    return out


async def read_title_dna_packed(pool_or_conn: Any, keys) -> dict:
    """The request path's read: {(id, media_type): ``pack_ext`` dict}.

    The build stores each title packed (migration 0002), so this is a
    copy and a base64 per title. asyncpg would otherwise turn every
    ``real[]`` element into a Python float, ~15 ms for 300 candidates of
    the 20 ms cre gives an Enricher. A row written before 0002 still has
    only the arrays: those come as ``array_send`` bytes and are decoded a
    column at a time (``unsend_column``)."""
    ids = [int(k[0]) for k in keys]
    types = [k[1] for k in keys]
    old = ", ".join(f"CASE WHEN d.dna IS NULL THEN array_send(d.{c}) END AS {c}"
                    for c in DNA_PARTS + ("dir_overview",))
    rows = await pool_or_conn.fetch(
        f"SELECT d.media_id, d.media_type, d.lead_ids, d.dna, d.dims, d.overview_f4, {old}"
        f" FROM {SCHEMA}.title_dna d"
        " JOIN unnest($1::bigint[], $2::text[]) AS k(id, mt)"
        " ON d.media_id = k.id AND d.media_type = k.mt", ids, types)
    out = {}
    legacy = []
    for r in rows:
        key = (int(r["media_id"]), r["media_type"])
        leads = r["lead_ids"]
        out[key] = {"dna": _b64(r["dna"]), "dims": list(r["dims"] or ()),
                    "dir_overview": _b64(r["overview_f4"]),
                    "lead_ids": None if leads is None else [int(x) for x in leads]}
        if r["dna"] is None and any(r[c] is not None for c in DNA_PARTS + ("dir_overview",)):
            legacy.append(r)
    if legacy:
        blocks = [unsend_column([r[c] for r in legacy]) for c in DNA_PARTS]
        dims = [0 if b is None else b.shape[1] for b in blocks]
        ov = unsend_column([r["dir_overview"] for r in legacy])
        for i, r in enumerate(legacy):
            rec = out[(int(r["media_id"]), r["media_type"])]
            if any(r[c] is not None for c in DNA_PARTS):
                rec["dna"] = _b64(np.hstack([b[i] for b in blocks if b is not None])
                                  .astype("<f4").tobytes())
                rec["dims"] = dims
            if r["dir_overview"] is not None:
                rec["dir_overview"] = _b64(_f4(ov[i]))
    return out
