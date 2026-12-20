"""Build time on a synthetic catalog the size of a real mirror.

    python benchmarks/bench_build.py --titles 20000

People are drawn with a heavy tail (a few work a lot, most once), which
is what TMDB credits look like.
"""

import argparse
import random
import time

import numpy as np

from cine_rec_person_dna import build
from cine_rec_person_dna.catalog import Catalog, Title
from cine_rec_person_dna.layer import PersonDnaFeatures
from cine_rec_person_dna._api import Entity

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
          "Family", "Fantasy", "History", "Horror", "Music", "Mystery", "Romance",
          "Science Fiction", "Thriller", "War", "Western"]


def synthetic(n_titles: int, seed: int = 0) -> Catalog:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    kws = [f"kw{i}" for i in range(4000)]
    cat = Catalog()
    n_people = n_titles * 6
    for t in range(n_titles):
        key = (t + 1, "tv" if rng.random() < 0.2 else "movie")
        cat.add_title(Title(
            key=key, title=f"t{t}", genres=rng.sample(GENRES, rng.randint(1, 3)),
            keywords=rng.sample(kws, rng.randint(0, 15)),
            vote_average=rng.uniform(4, 9), vote_count=int(np_rng.pareto(1.2) * 50),
            runtime=rng.randint(80, 170), year=rng.randint(1950, 2025),
            language="en" if rng.random() < 0.7 else "ja",
            overview_vec=np_rng.standard_normal(384).astype(np.float32)))
        people = (np_rng.zipf(1.6, 25) % n_people).tolist()
        for o, pid in enumerate(people[:15]):
            cat.add_cast(key, int(pid), f"p{pid}", o)
        for job, pid in zip(["Director", "Screenplay", "Director of Photography",
                             "Original Music Composer", "Editor", "Producer", "Casting"],
                            people[15:]):
            cat.add_crew(key, int(pid) + n_people, f"c{pid}", job)
    return cat.finalize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", type=int, default=20000)
    a = ap.parse_args()
    t0 = time.time()
    cat = synthetic(a.titles)
    print(f"catalog {len(cat)} titles / {len(cat.credits)} credits: {time.time() - t0:.1f}s")
    t0 = time.time()
    dna = build(cat)
    print(f"build: {len(dna.profiles)} profiles in {time.time() - t0:.1f}s")

    keys = [k for k in dna.titles.keys if np.any(dna.titles.director[dna.titles.index[k]])]
    ents = []
    for k in keys[:170]:
        r = dna.titles.row(k)
        ents.append(Entity(key=k, ext={"person_dna": {
            "director_vec": r["director"], "director_style": r["director_style"],
            "cast_vec": r["cast"], "crew_vec": r["crew"], "collab_vec": r["collab"],
            "dir_overview": r.get("dir_overview")}}))
    f = PersonDnaFeatures()
    seeds, cands = ents[:20], ents[20:170]
    f.compute_batch(seeds, cands)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        f.compute_batch(seeds, cands)
        ts.append((time.perf_counter() - t0) * 1000)
    print(f"compute_batch 20 x 150: median {np.median(ts):.2f} ms, max {max(ts):.2f} ms")


if __name__ == "__main__":
    main()
