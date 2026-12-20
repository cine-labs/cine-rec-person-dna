"""Title DNA: person profiles folded back onto each title.

The engine compares titles, not people, so every title gets the
profiles of the people who made it, averaged per side:

- ``director``      — taste of its directors (genre + topic + style)
- ``director_style``— the raw style axes of its directors (z-scores)
- ``cast``          — taste of its cast, leads weighted up
- ``crew``          — writer / DP / composer / editor
- ``collab``        — where the whole team sits in the collaboration graph
- ``dir_overview``  — what its directors' films are about (overview centroid)
- ``lead_ids``      — first three billed actors, for the lead-actor decay

``embedding()`` concatenates the side vectors into one fixed-size
vector. Each side is L2-normalised and scaled by sqrt(weight), so the
cosine of two such vectors is the weighted mean of the per-side
cosines — that is what lets it live in a plain pgvector column and be
used by cre's existing KNN and cosine code as just another space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .catalog import ACTOR, Catalog, MediaKey
from .profiles import Profiles

DIRECTOR_ROLES = ("director",)
CREW_ROLES = ("writer", "dp", "composer", "editor")
SIDES = ("director", "cast", "crew", "collab")
DEFAULT_SIDE_WEIGHTS = {"director": 0.35, "cast": 0.25, "crew": 0.2, "collab": 0.2}
TASTE_WEIGHTS = {"genre": 0.35, "topic": 0.4, "style": 0.25}


def _unit(M: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(M, axis=-1, keepdims=True)
    return np.divide(M, n, out=np.zeros_like(M, dtype=float), where=n > 0)


def taste_matrix(p: Profiles) -> np.ndarray:
    """Per profile row: [genre, topic, style] blocks, unit each, scaled."""
    parts = [
        _unit(p.genre) * np.sqrt(TASTE_WEIGHTS["genre"]),
        _unit(p.topic) * np.sqrt(TASTE_WEIGHTS["topic"]) if p.topic.shape[1] else None,
        _unit(p.style) * np.sqrt(TASTE_WEIGHTS["style"]),
    ]
    return np.hstack([x for x in parts if x is not None])


@dataclass
class TitleDNA:
    keys: List[MediaKey]
    index: Dict[MediaKey, int]
    director: np.ndarray
    director_style: np.ndarray
    cast: np.ndarray
    crew: np.ndarray
    collab: np.ndarray
    dir_overview: Optional[np.ndarray]
    lead_ids: List[List[int]]

    def side(self, name: str) -> np.ndarray:
        return getattr(self, name)

    def embedding(self, weights: Optional[Dict[str, float]] = None) -> tuple:
        """-> (T × dim float32 matrix, mask of titles that have any side)."""
        w = weights or DEFAULT_SIDE_WEIGHTS
        parts = [_unit(self.side(s)) * np.sqrt(w.get(s, 0.0)) for s in SIDES]
        E = np.hstack(parts)
        has = np.linalg.norm(E, axis=1) > 0
        return _unit(E).astype(np.float32), has

    def row(self, key: MediaKey) -> Optional[dict]:
        i = self.index.get(key)
        if i is None:
            return None
        out = {s: self.side(s)[i] for s in ("director", "director_style", "cast", "crew",
                                             "collab")}
        if self.dir_overview is not None:
            out["dir_overview"] = self.dir_overview[i]
        out["lead_ids"] = self.lead_ids[i]
        return out


def build_title_dna(cat: Catalog, p: Profiles) -> TitleDNA:
    keys = sorted(cat.titles)
    index = {k: i for i, k in enumerate(keys)}
    T = len(keys)
    taste = taste_matrix(p)
    td, sd, cd = taste.shape[1], p.style.shape[1], p.collab.shape[1]
    od = p.overview.shape[1] if p.overview is not None else 0

    director = np.zeros((T, td))
    director_style = np.zeros((T, sd))
    cast = np.zeros((T, td))
    crew = np.zeros((T, td))
    collab = np.zeros((T, cd))
    dir_ov = np.zeros((T, od)) if od else None
    leads: List[List[int]] = [[] for _ in range(T)]

    for key, credits in cat.by_title().items():
        i = index[key]
        acc = {"d": [], "c": [], "w": [], "k": []}
        billed = sorted((c for c in credits if c.role == ACTOR), key=lambda c: c.cast_order)
        leads[i] = [c.person_id for c in billed[:3]]
        for c in credits:
            r = p.index.get((c.person_id, c.role))
            if r is None:
                continue
            acc["k"].append((r, c.weight))
            if c.role in DIRECTOR_ROLES:
                acc["d"].append((r, 1.0))
            elif c.role == ACTOR:
                acc["c"].append((r, c.weight))
            elif c.role in CREW_ROLES:
                acc["w"].append((r, 1.0))

        def avg(M: np.ndarray, items: Sequence[tuple]) -> np.ndarray:
            rows = [r for r, _ in items]
            w = np.array([x for _, x in items])
            return (M[rows] * w[:, None]).sum(axis=0) / w.sum()

        if acc["d"]:
            director[i] = avg(taste, acc["d"])
            director_style[i] = avg(p.style, acc["d"])
            if dir_ov is not None:
                dir_ov[i] = avg(p.overview, acc["d"])
        if acc["c"]:
            cast[i] = avg(taste, acc["c"])
        if acc["w"]:
            crew[i] = avg(taste, acc["w"])
        if acc["k"] and cd:
            collab[i] = avg(p.collab, acc["k"])

    return TitleDNA(
        keys=keys, index=index, director=_unit(director), director_style=director_style,
        cast=_unit(cast), crew=_unit(crew), collab=_unit(collab),
        dir_overview=_unit(dir_ov) if dir_ov is not None else None, lead_ids=leads,
    )


def nearest_titles(dna: TitleDNA, key: MediaKey, k: int = 10,
                   weights: Optional[Dict[str, float]] = None) -> List[tuple]:
    E, has = dna.embedding(weights)
    i = dna.index.get(key)
    if i is None or not has[i]:
        return []
    sims = E @ E[i]
    sims[i] = -np.inf
    sims[~has] = -np.inf
    order = np.argsort(-sims)[:k]
    return [(dna.keys[j], float(sims[j])) for j in order]
