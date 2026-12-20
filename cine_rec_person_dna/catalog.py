"""In-memory catalog: titles + credits, the one shape every builder reads.

Sources (TMDB JSON payloads, the cre Postgres mirror) all normalize into
`Catalog`. Builders never look at where the data came from.

Keys are always (tmdb_id, media_type) — movie 155 and tv 155 are
different titles (cre invariant 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MediaKey = Tuple[int, str]

# TMDB crew job -> role. Anything not listed is dropped. The roles are
# what a profile is built for: the same person directing and writing
# gets two profiles, because "what Tarantino writes" and "how Tarantino
# directs" are separate signals.
JOB_ROLES: Dict[str, str] = {
    "Director": "director",
    "Creator": "director",  # tv showrunner — the closest tv analogue
    "Writer": "writer",
    "Screenplay": "writer",
    "Teleplay": "writer",
    "Story": "writer",
    "Novel": "writer",
    "Original Story": "writer",
    "Director of Photography": "dp",
    "Original Music Composer": "composer",
    "Music": "composer",
    "Editor": "editor",
    "Producer": "producer",
    "Casting": "casting",
    "Production Design": "designer",
}

ACTOR = "actor"
ROLES: Tuple[str, ...] = (
    "director", "actor", "writer", "dp", "composer", "editor",
    "producer", "casting", "designer",
)

# Cast deeper than this is extras; it adds rows, not signal.
DEFAULT_CAST_DEPTH = 15


@dataclass
class Title:
    key: MediaKey
    title: str
    genres: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    vote_average: float = 0.0
    vote_count: int = 0
    popularity: float = 0.0
    runtime: Optional[int] = None
    year: Optional[int] = None
    language: Optional[str] = None
    collection_id: Optional[int] = None
    budget: Optional[int] = None
    overview_vec: Optional[np.ndarray] = None

    @property
    def media_type(self) -> str:
        return self.key[1]


@dataclass(frozen=True)
class Credit:
    person_id: int
    key: MediaKey
    role: str
    cast_order: Optional[int] = None  # actors only

    @property
    def weight(self) -> float:
        """How much this credit says about the person.

        Leads define an actor far more than the 12th-billed part; crew
        credits count fully.
        """
        if self.cast_order is None:
            return 1.0
        return 1.0 / (1.0 + self.cast_order)


@dataclass
class Catalog:
    titles: Dict[MediaKey, Title] = field(default_factory=dict)
    credits: List[Credit] = field(default_factory=list)
    names: Dict[int, str] = field(default_factory=dict)

    # -- building ---------------------------------------------------------
    def add_title(self, t: Title) -> None:
        self.titles[t.key] = t

    def add_cast(self, key: MediaKey, person_id: int, name: str, order: int,
                 depth: int = DEFAULT_CAST_DEPTH) -> None:
        if order >= depth:
            return
        self.names.setdefault(person_id, name)
        self.credits.append(Credit(person_id, key, ACTOR, order))

    def add_crew(self, key: MediaKey, person_id: int, name: str, job: str) -> bool:
        role = JOB_ROLES.get(job)
        if role is None:
            return False
        self.names.setdefault(person_id, name)
        self.credits.append(Credit(person_id, key, role))
        return True

    def finalize(self) -> "Catalog":
        """Drop credits on unknown titles and duplicate (person, title, role).

        A writer credited for both Screenplay and Story on one film is one
        writer credit; an actor in two parts keeps the higher billing.
        """
        best: Dict[Tuple[int, MediaKey, str], Credit] = {}
        for c in self.credits:
            if c.key not in self.titles:
                continue
            k = (c.person_id, c.key, c.role)
            prev = best.get(k)
            if prev is None or (c.cast_order is not None and prev.cast_order is not None
                                and c.cast_order < prev.cast_order):
                best[k] = c
        self.credits = list(best.values())
        return self

    # -- reading ----------------------------------------------------------
    def keys(self) -> List[MediaKey]:
        return list(self.titles)

    def by_person_role(self) -> Dict[Tuple[int, str], List[Credit]]:
        out: Dict[Tuple[int, str], List[Credit]] = {}
        for c in self.credits:
            out.setdefault((c.person_id, c.role), []).append(c)
        return out

    def by_title(self) -> Dict[MediaKey, List[Credit]]:
        out: Dict[MediaKey, List[Credit]] = {}
        for c in self.credits:
            out.setdefault(c.key, []).append(c)
        return out

    def find_people(self, name: str) -> List[int]:
        low = name.strip().lower()
        exact = [pid for pid, n in self.names.items() if n.lower() == low]
        if exact:
            return exact
        return [pid for pid, n in self.names.items() if low in n.lower()]

    def overview_dim(self) -> int:
        for t in self.titles.values():
            if t.overview_vec is not None:
                return int(t.overview_vec.shape[0])
        return 0

    def __len__(self) -> int:
        return len(self.titles)


def merge(catalogs: Iterable[Catalog]) -> Catalog:
    """Later catalogs win on title fields; an overview embedding or a
    budget missing there is kept from an earlier one (the DB has the
    embeddings, a TMDB dump has the full credits)."""
    out = Catalog()
    for c in catalogs:
        for key, t in c.titles.items():
            old = out.titles.get(key)
            if old is not None:
                if t.overview_vec is None:
                    t.overview_vec = old.overview_vec
                if t.budget is None:
                    t.budget = old.budget
                if not t.keywords:
                    t.keywords = old.keywords
            out.titles[key] = t
        out.credits.extend(c.credits)
        for pid, n in c.names.items():
            out.names.setdefault(pid, n)
    return out.finalize()


def year_of(date: Optional[str]) -> Optional[int]:
    if not date or len(str(date)) < 4:
        return None
    try:
        return int(str(date)[:4])
    except ValueError:
        return None


def as_vec(v: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    if v is None:
        return None
    if isinstance(v, str):  # pgvector text form "[0.1,0.2,...]"
        s = v.strip().strip("[]")
        if not s:
            return None
        return np.array([float(x) for x in s.split(",")], dtype=np.float32)
    arr = np.asarray(v, dtype=np.float32)
    return arr if arr.size else None
