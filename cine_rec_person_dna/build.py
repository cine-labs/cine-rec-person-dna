"""One build = profiles + title DNA + kindred directors, saved to a folder.

    dna = build(catalog)
    dna.save("out/")             # npz + json, no DB needed
    dna = PersonDNA.load("out/")
    dna.show("Christopher Nolan", role="director")
    dna.similar("Christopher Nolan", role="director")
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from . import __version__
from .catalog import Catalog
from .profiles import QUALITY_FIELDS, STYLE_AXES, Config, Profiles, build_profiles, describe
from .title_dna import TitleDNA, build_title_dna

KINDRED_ROLES = ("director",)


@dataclass
class PersonDNA:
    profiles: Profiles
    titles: TitleDNA
    kindred: Dict[int, List[tuple]]    # director row -> [(neighbor row, similarity)]
    build_id: str

    # -- reading ----------------------------------------------------------
    def show(self, who: Union[str, int], role: Optional[str] = None) -> List[dict]:
        return [describe(self.profiles, r) for r in self.profiles.rows_for(who, role=role)]

    def similar(self, who: Union[str, int], role: Optional[str] = None, k: int = 10,
                same_role: bool = True) -> List[dict]:
        rows = self.profiles.rows_for(who, role=role)
        if not rows:
            return []
        return self.profiles.nearest(rows[0], k=k, same_role=same_role)

    def rank(self, role: str, by: str = "lift", min_credits: int = 5,
             k: int = 20) -> List[dict]:
        p = self.profiles
        if by in p.quality:
            v = p.quality[by]
        elif by in STYLE_AXES:
            v = p.style[:, STYLE_AXES.index(by)]
        else:
            raise ValueError(f"unknown axis {by!r}")
        rows = [i for i, (_, r) in enumerate(p.people)
                if r == role and p.n_credits[i] >= min_credits]
        rows.sort(key=lambda i: -v[i])
        return [{"name": p.names.get(p.people[i][0]), "person_id": p.people[i][0],
                 "credits": int(p.n_credits[i]), by: round(float(v[i]), 3),
                 "score": round(float(p.quality["score"][i]), 2)} for i in rows[:k]]

    # -- persistence -----------------------------------------------------
    def save(self, out: Union[str, Path]) -> Path:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        p, t = self.profiles, self.titles
        mats = {
            "n_credits": p.n_credits, "first_year": p.first_year, "last_year": p.last_year,
            "versatility": p.versatility, "genre": p.genre, "genre_share": p.genre_share,
            "topic": p.topic, "tone": p.tone, "tone_share": p.tone_share,
            "tone_catalog_share": p.tone_catalog_share, "style": p.style, "style_raw": p.style_raw,
            "collab": p.collab, "genre_catalog_share": p.genre_catalog_share,
            **{f"q_{k}": v for k, v in p.quality.items()},
        }
        if p.overview is not None:
            mats["overview"] = p.overview
        np.savez_compressed(out / "profiles.npz", **mats)
        tm = {"director": t.director, "director_style": t.director_style, "cast": t.cast,
              "crew": t.crew, "collab": t.collab}
        if t.dir_overview is not None:
            tm["dir_overview"] = t.dir_overview
        np.savez_compressed(out / "title_dna.npz", **tm)
        used = {pid for pid, _ in p.people}
        for rows in p.partners.values():
            used.update(o for o, _ in rows)
        meta = {
            "version": __version__, "build_id": self.build_id,
            "config": asdict(p.config),
            "people": p.people, "names": {str(k): p.names[k] for k in used if k in p.names},
            "genre_names": p.genre_names, "topic_terms": p.topic_terms,
            "tone_names": p.tone_names,
            "quality_fields": list(QUALITY_FIELDS), "style_axes": list(STYLE_AXES),
            "partners": {str(k): v for k, v in p.partners.items()},
            "top_titles": {str(k): [[list(x[0]), x[1], x[2], x[3]] for x in v]
                           for k, v in p.top_titles.items()},
            "title_keys": [list(k) for k in t.keys], "lead_ids": t.lead_ids,
            "kindred": {str(k): v for k, v in self.kindred.items()},
        }
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        with open(out / "profiles.jsonl", "w", encoding="utf-8") as fh:
            for i in range(len(p)):
                fh.write(json.dumps(describe(p, i), ensure_ascii=False) + "\n")
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PersonDNA":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        m = np.load(path / "profiles.npz")
        cfg = Config.from_mapping(meta["config"])
        people = [tuple(x) for x in meta["people"]]
        p = Profiles(
            people=people, index={k: i for i, k in enumerate(people)},
            names={int(k): v for k, v in meta["names"].items()},
            n_credits=m["n_credits"], first_year=m["first_year"], last_year=m["last_year"],
            quality={k: m[f"q_{k}"] for k in meta["quality_fields"]},
            versatility=m["versatility"], genre=m["genre"], genre_share=m["genre_share"],
            genre_names=meta["genre_names"], topic=m["topic"],
            topic_terms=[[tuple(x) for x in t] for t in meta["topic_terms"]],
            tone=m["tone"], tone_share=m["tone_share"], tone_names=meta["tone_names"],
            tone_catalog_share=m["tone_catalog_share"],
            style=m["style"], style_raw=m["style_raw"],
            overview=m["overview"] if "overview" in m else None, collab=m["collab"],
            partners={int(k): [tuple(x) for x in v] for k, v in meta["partners"].items()},
            top_titles={int(k): [(tuple(x[0]), x[1], x[2], x[3]) for x in v]
                        for k, v in meta["top_titles"].items()},
            genre_catalog_share=m["genre_catalog_share"], config=cfg,
        )
        tm = np.load(path / "title_dna.npz")
        keys = [(int(a), b) for a, b in meta["title_keys"]]
        t = TitleDNA(
            keys=keys, index={k: i for i, k in enumerate(keys)}, director=tm["director"],
            director_style=tm["director_style"], cast=tm["cast"], crew=tm["crew"],
            collab=tm["collab"],
            dir_overview=tm["dir_overview"] if "dir_overview" in tm else None,
            lead_ids=meta["lead_ids"],
        )
        kindred = {int(k): [tuple(x) for x in v] for k, v in meta["kindred"].items()}
        return cls(profiles=p, titles=t, kindred=kindred, build_id=meta["build_id"])


def _kindred(p: Profiles, k: int = 10) -> Dict[int, List[tuple]]:
    out: Dict[int, List[tuple]] = {}
    for role in KINDRED_ROLES:
        rows = np.array([i for i, (_, r) in enumerate(p.people) if r == role], dtype=int)
        for i in rows:
            others = rows[rows != i]
            if not len(others):
                continue
            sim, _ = p.similarity(int(i), others)
            order = np.argsort(-sim)[:k]
            out[int(i)] = [(int(others[j]), round(float(sim[j]), 4)) for j in order
                           if sim[j] > 0]
    return out


def build(cat: Catalog, config: Optional[Config] = None, kindred_k: int = 10) -> PersonDNA:
    p = build_profiles(cat, config)
    t = build_title_dna(cat, p)
    h = hashlib.sha1()
    h.update(f"{__version__}:{len(cat)}:{len(cat.credits)}:{time.time()}".encode())
    return PersonDNA(profiles=p, titles=t, kindred=_kindred(p, kindred_k),
                     build_id=h.hexdigest()[:12])
