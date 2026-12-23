"""The person_dna layer: what cre sees once ``CINE_REC_LAYERS=person_dna``.

- Enricher ``title_dna`` — one query for all seeds/candidates, writes
  the title's side vectors to ``ext["person_dna"]`` (packed, see ``store.pack_ext``).
- FeatureProvider — 6 features, all cosine-type matrix products over
  (seeds × candidates), so 20 × 150 pairs is a handful of numpy calls.
- RecallChannel ``kindred_directors`` — titles by directors whose
  profile is closest to the seed's directors (precomputed, no ANN).
- Reranker ``lead_actor_decay`` — the 3rd+ result with the same lead
  actor is pushed down, like cre's auteur decay does for directors.
- EmbeddingSpace ``crew`` — the title DNA as one pgvector column.

Every default weight is 0: switching the layer on changes nothing in
the ranking until weights are fitted (eval/tune_weights.py --layers).
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import __version__
from ._api import SUPPORTED_API_VERSION, EmbeddingSpace, FeatureSpec, Job, Migration, Recalled
from .store import DNA_PARTS, SCHEMA, migrations, read_title_dna_packed

NAME = "person_dna"
EXT_KEYS = frozenset({"dna", "dims", "dir_overview", "lead_ids"})  # store.pack_ext
DECAY = (1.0, 1.0, 0.85, 0.72, 0.6)   # by how many times the lead already appeared


def _ext(entity: Any) -> Mapping[str, Any]:
    ext = getattr(entity, "ext", None)
    if ext is None and isinstance(entity, Mapping):
        ext = entity.get("ext")
    return (ext or {}).get(NAME) or {}


def _matrix(exts: Sequence[Mapping[str, Any]], key: str, width: int) -> np.ndarray:
    """One side's base64 float32 strings as a (rows, width/4) matrix, in a
    single ``frombuffer``; a row without one (or of another width) is zeros."""
    zero = bytes(width)
    bufs = []
    for x in exts:
        s = x.get(key)
        b = base64.b64decode(s) if isinstance(s, str) else zero
        bufs.append(b if len(b) == width else zero)
    return np.frombuffer(b"".join(bufs), "<f4").reshape(len(exts), -1).astype(np.float64)


def _side(entities: Sequence[Any]) -> Dict[str, Optional[np.ndarray]]:
    """{part: (rows, dim) matrix or None} for seeds or candidates."""
    exts = [_ext(e) for e in entities]
    out: Dict[str, Optional[np.ndarray]] = {p: None for p in DNA_PARTS}
    out["dir_overview"] = None
    ref = next((x for x in exts if x.get("dna")), None)
    if ref is not None:
        dims = list(ref["dims"])
        same = [x if list(x.get("dims") or ()) == dims else {} for x in exts]
        M = _matrix(same, "dna", 4 * sum(dims))
        pos = 0
        for p, d in zip(DNA_PARTS, dims):
            if d:
                out[p] = M[:, pos:pos + d]
            pos += d
    ov = next((x["dir_overview"] for x in exts if x.get("dir_overview")), None)
    if ov is not None:
        out["dir_overview"] = _matrix(exts, "dir_overview", len(base64.b64decode(ov)))
    return out


def _pair(S: Dict[str, Optional[np.ndarray]], C: Dict[str, Optional[np.ndarray]], key: str):
    s, c = S[key], C[key]
    if s is None or c is None or s.shape[1] != c.shape[1]:
        return None, None
    return s, c


def _cos(S: Optional[np.ndarray], C: Optional[np.ndarray], shape) -> np.ndarray:
    if S is None or C is None:
        return np.zeros(shape)
    sn = np.linalg.norm(S, axis=1, keepdims=True)
    cn = np.linalg.norm(C, axis=1, keepdims=True)
    S = np.divide(S, sn, out=np.zeros_like(S), where=sn > 0)
    C = np.divide(C, cn, out=np.zeros_like(C), where=cn > 0)
    return S @ C.T


def _style_sim(S: Optional[np.ndarray], C: Optional[np.ndarray], shape) -> np.ndarray:
    """exp(-|a-b|² / 2A): 1 for the same temperament, ~0.37 for two
    random directors (z-scored axes), 0 when either side has none."""
    if S is None or C is None:
        return np.zeros(shape)
    A = S.shape[1]
    d2 = ((S[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    out = np.exp(-d2 / (2.0 * A))
    s_has = np.any(S != 0, axis=1)
    c_has = np.any(C != 0, axis=1)
    return out * s_has[:, None] * c_has[None, :]


class TitleDnaEnricher:
    name = "title_dna"
    scope = "both"
    provides = EXT_KEYS

    async def enrich(self, ctx, keys) -> Dict[tuple, Dict[str, Any]]:
        # one base64 float32 string per title (store.pack_ext): JSON, as cre
        # requires, and cheap to validate, cache and decode
        return await read_title_dna_packed(ctx.pool, keys)


class PersonDnaFeatures:
    specs = (
        FeatureSpec("director_dna", "similar directing style", 0.0, lo=-1.0, hi=1.0),
        FeatureSpec("director_style", "similar directing temperament", 0.0, lo=0.0, hi=1.0),
        FeatureSpec("cast_persona", "similar kind of cast", 0.0),
        FeatureSpec("crew_signature", "similar creative team", 0.0),
        FeatureSpec("collab_circle", "same creative circle", 0.0),
        FeatureSpec("auteur_overview", "director tells similar stories", 0.0),
    )
    requires = frozenset({f"{NAME}.{k}" for k in EXT_KEYS - {"lead_ids"}})
    needs_core_vector = False

    def compute_batch(self, seeds: Sequence[Any], cands: Sequence[Any],
                      pair: Any = None) -> np.ndarray:
        shape = (len(seeds), len(cands))
        S, C = _side(seeds), _side(cands)
        out = np.stack([
            _cos(*_pair(S, C, "director_vec"), shape),
            _style_sim(*_pair(S, C, "director_style"), shape),
            _cos(*_pair(S, C, "cast_vec"), shape),
            _cos(*_pair(S, C, "crew_vec"), shape),
            _cos(*_pair(S, C, "collab_vec"), shape),
            _cos(*_pair(S, C, "dir_overview"), shape),
        ], axis=-1)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


KINDRED_SQL = f"""
    WITH seeds AS (
        SELECT s.id, s.mt, s.ord FROM unnest($1::bigint[], $2::text[])
            WITH ORDINALITY AS s(id, mt, ord)
    ),
    seed_dirs AS (
        SELECT DISTINCT s.ord, c.person_id
        FROM seeds s JOIN {{crew}} c ON c.media_id = s.id AND c.media_type = s.mt
        WHERE c.job IN ('Director', 'Creator')
    ),
    near AS (
        SELECT d.ord, k.neighbor_id, k.similarity
        FROM seed_dirs d
        JOIN {SCHEMA}.kindred k ON k.person_id = d.person_id AND k.role = 'director'
    ),
    picks AS (
        SELECT n.ord, c.media_id, c.media_type, max(n.similarity) AS sim,
               max(COALESCE(m.vote_count, 0)) AS votes
        FROM near n
        JOIN {{crew}} c ON c.person_id = n.neighbor_id AND c.job IN ('Director', 'Creator')
        JOIN {{media}} m ON m.id = c.media_id AND m.media_type = c.media_type
        WHERE NOT m.adult
        GROUP BY n.ord, c.media_id, c.media_type
    )
    SELECT ord, media_id, media_type, sim FROM (
        SELECT p.*, row_number() OVER (PARTITION BY p.ord
                                       ORDER BY p.sim DESC, p.votes DESC) AS rn
        FROM picks p
    ) x WHERE rn <= $3
    ORDER BY ord, rn
"""


class KindredDirectors:
    name = "kindred_directors"
    gate_exempt = True
    order = 100
    max_per_seed = 40

    async def recall(self, ctx, seeds: Sequence[Any]) -> List[List[Recalled]]:
        from .sources import _table

        keys = [getattr(s, "key", s) for s in seeds]
        if not keys:
            return []
        sql = KINDRED_SQL.replace("{crew}", _table("tmdb_crew")).replace(
            "{media}", _table("tmdb_media"))
        rows = await ctx.pool.fetch(sql, [int(k[0]) for k in keys], [k[1] for k in keys],
                                    self.max_per_seed)
        out: List[List[Recalled]] = [[] for _ in keys]
        seed_set = set(keys)
        for r in rows:
            key = (int(r["media_id"]), r["media_type"])
            if key not in seed_set:
                out[int(r["ord"]) - 1].append(Recalled(key, float(r["sim"])))
        return out


class LeadActorDecay:
    name = "lead_actor_decay"
    stage = "pre_cache"
    order = 250

    def rerank(self, ctx, rows: List[dict]) -> List[dict]:
        seen: Dict[int, int] = {}
        changed = False
        for row in rows:
            leads = _ext(row).get("lead_ids") or []
            if not leads:
                continue
            lead = int(leads[0])
            n = seen.get(lead, 0)
            factor = DECAY[min(n, len(DECAY) - 1)]
            if factor < 1.0 and "score" in row:
                row["score"] = float(row["score"]) * factor
                changed = True
            seen[lead] = n + 1
        if changed:
            rows.sort(key=lambda r: -float(r.get("score", 0.0)))
        return rows


class PersonDnaLayer:
    name = NAME
    version = __version__
    api_version = SUPPORTED_API_VERSION
    reads_user_data = False

    def __init__(self) -> None:
        self._token: Optional[str] = None
        self._token_at = 0.0

    def features(self):
        return [PersonDnaFeatures()]

    def channels(self):
        return [KindredDirectors()]

    def enrichers(self):
        return [TitleDnaEnricher()]

    def rerankers(self):
        return [LeadActorDecay()]

    def spaces(self):
        return [EmbeddingSpace(key="crew", column="embedding_crew", table="tmdb_movies",
                               cosine_weight=10.0)]

    def migrations(self):
        return [Migration(mid, sql) for mid, sql in migrations()]

    def jobs(self):
        return [Job(name="build", run=build_job)]

    async def setup(self, pool, config) -> None:
        self.config = dict(config or {})

    async def cache_token(self, pool) -> str:
        """The build id, re-read at most once a minute."""
        now = time.monotonic()
        if self._token is None or now - self._token_at > 60:
            try:
                v = await pool.fetchval(f"SELECT value #>> '{{}}' FROM {SCHEMA}.meta"
                                        " WHERE key = 'build_id'")
            except Exception:
                v = None
            self._token = v or "none"
            self._token_at = now
        return self._token


async def build_job(pool, since=None, config: Optional[dict] = None) -> dict:
    """Full rebuild from the cre catalog. ``since`` is accepted for the
    job interface; a rebuild is cheap enough that it is not used yet."""
    from .build import build
    from .profiles import Config
    from .sources import load_postgres
    from .store import migrate, write_build

    cat = await load_postgres(pool)
    dna = build(cat, Config.from_mapping(config))
    async with pool.acquire() as conn:
        await migrate(conn)
        return await write_build(conn, dna)


LAYER = PersonDnaLayer()
