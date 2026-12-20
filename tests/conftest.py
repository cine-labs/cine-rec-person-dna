"""Synthetic TMDB payloads with known structure.

Three directors with clear, different signatures:

- 9001 "Dark Auteur":   crime/thriller, heist/revenge keywords, long films,
                        always the same composer and DP, high ratings
- 9002 "Family Maker":  animation/family, friendship/magic keywords, short
- 9003 "Noir Twin":     like 9001 (crime/thriller, heist/revenge), other crew
- 9004 "One Hit":       only 3 films, all rated 9.5 on few votes
"""

from __future__ import annotations

import random
from typing import List

import pytest

from cine_rec_person_dna.catalog import Catalog
from cine_rec_person_dna.sources import add_payload

DARK_KW = ["heist", "revenge", "betrayal", "gangster", "police", "murder"]
FAMILY_KW = ["friendship", "magic", "talking animal", "adventure", "family", "dragon"]
FILLER_KW = [f"kw{i}" for i in range(40)]


def _payload(tid: int, title: str, genres: List[str], kws: List[str], year: int,
             runtime: int, rating: float, votes: int, director: int, composer: int,
             dp: int, cast: List[int], lang: str = "en", coll=None) -> dict:
    return {
        "id": tid, "title": title, "adult": False,
        "genres": [{"id": i, "name": g} for i, g in enumerate(genres)],
        "keywords": {"keywords": [{"id": i, "name": k} for i, k in enumerate(kws)]},
        "release_date": f"{year}-05-01", "runtime": runtime, "vote_average": rating,
        "vote_count": votes, "popularity": votes / 100.0, "original_language": lang,
        "belongs_to_collection": {"id": coll} if coll else None, "budget": 0,
        "credits": {
            "cast": [{"id": a, "name": f"Actor {a}", "order": o} for o, a in enumerate(cast)],
            "crew": [
                {"id": director, "name": f"Director {director}", "job": "Director"},
                {"id": composer, "name": f"Composer {composer}",
                 "job": "Original Music Composer"},
                {"id": dp, "name": f"DP {dp}", "job": "Director of Photography"},
                {"id": director, "name": f"Director {director}", "job": "Screenplay"},
                {"id": 1, "name": "Catering", "job": "Catering"},
            ],
        },
    }


def synthetic_payloads(seed: int = 7) -> List[dict]:
    rng = random.Random(seed)
    out = []
    tid = 100
    names = {9001: "Dark Auteur", 9002: "Family Maker", 9003: "Noir Twin", 9004: "One Hit"}

    def films(director, n, genres, kw, runtime, rating, composer, dp, cast_pool, years):
        nonlocal tid
        for i in range(n):
            tid += 1
            kws = rng.sample(kw, 3) + rng.sample(FILLER_KW, 2)
            cast = rng.sample(cast_pool, 4)
            p = _payload(tid, f"{names[director]} {i}", genres, kws,
                         years[0] + i * (years[1] - years[0]) // max(1, n - 1),
                         runtime + rng.randint(-5, 5), rating + rng.uniform(-0.3, 0.3),
                         rng.randint(800, 5000), director, composer, dp, cast)
            for c in p["credits"]["crew"]:
                if c["id"] == director:
                    c["name"] = names[director]
            out.append(p)

    films(9001, 8, ["Crime", "Thriller"], DARK_KW, 150, 7.9, 501, 601,
          [1001, 1002, 1003, 1004, 1005, 1006], (1995, 2020))
    films(9002, 8, ["Animation", "Family"], FAMILY_KW, 90, 6.8, 502, 602,
          [2001, 2002, 2003, 2004, 2005, 2006], (2000, 2022))
    films(9003, 6, ["Crime", "Thriller"], DARK_KW, 140, 7.2, 503, 603,
          [3001, 3002, 3003, 3004, 3005], (2005, 2021))
    # a few one-off titles so genres/keywords have a background
    for i in range(30):
        tid += 1
        g = rng.choice([["Comedy"], ["Drama"], ["Romance", "Comedy"], ["Horror"]])
        out.append(_payload(tid, f"Filler {i}", g, rng.sample(FILLER_KW, 4),
                            1990 + i, 100, rng.uniform(5.5, 7.5), rng.randint(50, 3000),
                            8000 + i, 7000 + i, 7500 + i, [6000 + i, 6100 + i]))
    # One Hit: three 9.5s on very few votes
    for i in range(3):
        tid += 1
        out.append(_payload(tid, f"One Hit {i}", ["Drama"], rng.sample(FILLER_KW, 3),
                            2010 + i, 110, 9.5, 12, 9004, 504, 604, [4001, 4002]))
        out[-1]["credits"]["crew"][0]["name"] = "One Hit"
    return out


def synthetic_catalog(seed: int = 7) -> Catalog:
    cat = Catalog()
    for p in synthetic_payloads(seed):
        add_payload(cat, "movie", p)
    return cat.finalize()


@pytest.fixture(scope="session")
def cat() -> Catalog:
    return synthetic_catalog()


@pytest.fixture(scope="session")
def dna(cat):
    from cine_rec_person_dna import build

    return build(cat)
