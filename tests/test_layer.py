import asyncio
import json
import re

import numpy as np

from cine_rec_person_dna import LAYER
from cine_rec_person_dna._api import Entity
from cine_rec_person_dna.layer import NAME, LeadActorDecay, PersonDnaFeatures, PersonDnaLayer
from cine_rec_person_dna.store import pack_ext, unpack_dna, unsend_column, unsend_real


def entities(dna, keys):
    out = []
    for k in keys:
        r = dna.titles.row(k)
        parts = {"director_vec": r["director"], "director_style": r["director_style"],
                 "cast_vec": r["cast"], "crew_vec": r["crew"], "collab_vec": r["collab"]}
        dims = [dna.titles.director.shape[1], dna.titles.director_style.shape[1],
                dna.titles.cast.shape[1], dna.titles.crew.shape[1], dna.titles.collab.shape[1]]
        ext = pack_ext(parts, r.get("dir_overview"), r["lead_ids"], dims)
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


def _array_send(values, oid=700, nulls=()):
    """What Postgres' array_send returns for a 1-D real[] (oid 700)."""
    fmt = ">f4" if oid == 700 else ">f8"
    out = np.array([1, 1 if nulls else 0, oid, len(values), 1], ">i4").tobytes()
    for i, v in enumerate(values):
        if i in nulls:
            out += np.array([-1], ">i4").tobytes()
        else:
            size = np.array([np.dtype(fmt).itemsize], ">i4").tobytes()
            out += size + np.array([v], fmt).tobytes()
    return out


def test_unsend_real_reads_postgres_binary_arrays():
    v = [0.5, -1.25, 3.0]
    assert np.array_equal(unsend_real(_array_send(v)), np.array(v, np.float32))
    assert np.array_equal(unsend_real(_array_send(v, oid=701)), np.array(v, np.float32))
    assert np.array_equal(unsend_real(_array_send(v, nulls={1})), [0.5, 0.0, 3.0])
    assert unsend_real(None) is None
    assert len(unsend_real(np.array([0, 0, 700], ">i4").tobytes())) == 0


def test_unsend_column_batches_and_falls_back():
    a, b = [1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]
    M = unsend_column([_array_send(a), None, _array_send(b)])
    assert M.dtype == np.float32 and np.array_equal(M, [a, [0, 0, 0], b])
    # a NULL element or a shorter array takes the row-by-row path, same answer
    M = unsend_column([_array_send(a, nulls={1}), _array_send([7.0])])
    assert np.array_equal(M, [[1.0, 0.0, 3.0], [7.0, 0.0, 0.0]])
    assert unsend_column([None, None]) is None


def test_pack_ext_round_trip_and_json():
    parts = {"director_vec": [0.1, 0.2], "director_style": None, "cast_vec": [1.0],
             "crew_vec": [2.0, 3.0, 4.0], "collab_vec": [5.0]}
    ext = pack_ext(parts, [9.0, 8.0], [42, 7])
    assert json.loads(json.dumps(ext, allow_nan=False)) == ext
    assert ext["dims"] == [2, 0, 1, 3, 1] and ext["lead_ids"] == [42, 7]
    back = unpack_dna(ext)
    assert back["director_style"] is None
    for k, v in parts.items():
        if v is not None:
            assert np.allclose(back[k], v)
    assert np.allclose(back["dir_overview"], [9.0, 8.0])
    assert pack_ext({})["dna"] is None


def test_other_dims_score_zero_not_error(dna):
    keys = sorted(dna.titles.keys)[:4]
    seeds = entities(dna, keys[:2])
    odd = dict(entities(dna, keys[2:3])[0].ext[NAME])
    odd["dims"] = [1, 1, 1, 1, 1]
    odd["dna"] = pack_ext({"director_vec": [1.0], "director_style": [1.0], "cast_vec": [1.0],
                           "crew_vec": [1.0], "collab_vec": [1.0]})["dna"]
    cands = [Entity(key=keys[2], ext={NAME: odd})] + entities(dna, keys[3:4])
    F = PersonDnaFeatures().compute_batch(seeds, cands, None)
    assert F.shape == (2, 2, 6) and np.isfinite(F).all() and not F[:, 0, :5].any()


def test_a_missing_part_keeps_the_others():
    dims = [2, 1, 2, 2, 2]
    full = {"director_vec": [1.0, 0.0], "director_style": [0.5], "cast_vec": [0.0, 1.0],
            "crew_vec": [1.0, 1.0], "collab_vec": [1.0, 0.0]}
    no_director = {k: v for k, v in full.items() if k not in ("director_vec", "director_style")}
    seed = Entity(key=(1, "movie"), ext={NAME: pack_ext(full, dims=dims)})
    cand = Entity(key=(2, "movie"), ext={NAME: pack_ext(no_director, dims=dims)})
    F = PersonDnaFeatures().compute_batch([seed], [cand], None)[0, 0]
    assert F[0] == 0 and F[1] == 0          # no director: no director features
    assert np.allclose(F[2:5], 1.0)         # cast, crew and circle still count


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
