import asyncio
import re

import numpy as np

from cine_rec_person_dna import LAYER
from cine_rec_person_dna._api import Entity
from cine_rec_person_dna.layer import NAME, LeadActorDecay, PersonDnaFeatures, PersonDnaLayer


def entities(dna, keys):
    out = []
    for k in keys:
        r = dna.titles.row(k)
        ext = {kk: (list(v) if v is not None and not isinstance(v, list) else v)
               for kk, v in r.items()}
        ext = {"director_vec": ext["director"], "director_style": ext["director_style"],
               "cast_vec": ext["cast"], "crew_vec": ext["crew"], "collab_vec": ext["collab"],
               "dir_overview": ext.get("dir_overview"), "lead_ids": ext["lead_ids"]}
        out.append(Entity(key=k, ext={NAME: ext}))
    return out


def test_layer_shape_matches_spec():
    assert re.fullmatch(r"[a-z][a-z0-9_]*", LAYER.name)
    assert LAYER.api_version == 1 and LAYER.version
    specs = PersonDnaFeatures.specs
    assert len({s.name for s in specs}) == len(specs) == 6
    assert all(s.default_weight == 0.0 for s in specs)   # on, but changes nothing
    assert LAYER.migrations() and LAYER.spaces()[0].column == "embedding_crew"
    for ch in LAYER.channels():
        assert ch.order >= 100


def test_compute_batch(cat, dna):
    keys = sorted(cat.titles)
    dark = [k for k in keys if cat.titles[k].title.startswith("Dark Auteur")]
    twin = [k for k in keys if cat.titles[k].title.startswith("Noir Twin")]
    fam = [k for k in keys if cat.titles[k].title.startswith("Family Maker")]
    seeds = entities(dna, dark[:2])
    cands = entities(dna, dark[2:4] + twin[:2] + fam[:2])
    F = PersonDnaFeatures().compute_batch(seeds, cands, None)
    assert F.shape == (2, 6, 6) and F.dtype == np.float64 and np.isfinite(F).all()
    for j, s in enumerate(PersonDnaFeatures.specs):
        assert (F[..., j] >= s.lo - 1e-9).all() and (F[..., j] <= s.hi + 1e-9).all()
    director_dna = F[..., 0]
    # same director > noir twin > family director
    assert director_dna[:, :2].min() > director_dna[:, 2:4].max() > director_dna[:, 4:].max()
    # same circle only with the same team
    assert F[..., 4][:, :2].min() > F[..., 4][:, 4:].max()


def test_missing_ext_is_zero_not_error():
    F = PersonDnaFeatures().compute_batch([Entity(key=(1, "movie"))],
                                          [Entity(key=(2, "movie"))], None)
    assert F.shape == (1, 1, 6) and not F.any()


def test_lead_actor_decay():
    rows = [{"id": i, "score": 10.0 - i, "ext": {NAME: {"lead_ids": [7 if i < 4 else i]}}}
            for i in range(6)]
    out = LeadActorDecay().rerank(None, [dict(r) for r in rows])
    assert {r["id"] for r in out} == {r["id"] for r in rows}      # never adds or drops
    by_id = {r["id"]: r["score"] for r in out}
    assert by_id[0] == 10.0 and by_id[1] == 9.0                    # first two untouched
    assert by_id[2] < 8.0 and by_id[3] < by_id[2] * 1.0            # 3rd+ decays
    assert [r["score"] for r in out] == sorted((r["score"] for r in out), reverse=True)


def test_cache_token_degrades_without_tables():
    class Pool:
        async def fetchval(self, *a):
            raise RuntimeError("relation does not exist")

    assert asyncio.run(PersonDnaLayer().cache_token(Pool())) == "none"
