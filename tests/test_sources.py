import asyncio
import gzip
import json

from cine_rec_person_dna.catalog import Catalog
from cine_rec_person_dna.sources import add_payload, load_jsonl


def test_movie_payload_roles_and_filters(cat):
    roles = {(c.person_id, c.role) for c in cat.credits}
    assert (9001, "director") in roles
    assert (9001, "writer") in roles          # Screenplay -> writer
    assert (501, "composer") in roles
    assert (601, "dp") in roles
    assert not any(c.person_id == 1 for c in cat.credits)   # Catering dropped


def test_keys_are_id_and_media_type():
    cat = Catalog()
    add_payload(cat, "movie", {"id": 155, "title": "A", "genres": []})
    add_payload(cat, "tv", {"id": 155, "name": "B", "genres": []})
    cat.finalize()
    assert set(cat.titles) == {(155, "movie"), (155, "tv")}


def test_tv_prefers_aggregate_credits_and_creator():
    cat = Catalog()
    add_payload(cat, "tv", {
        "id": 1396, "name": "Show", "first_air_date": "2008-01-20",
        "episode_run_time": [47], "genres": [{"name": "Crime"}],
        "keywords": {"results": [{"name": "Drug Dealer"}]},
        "created_by": [{"id": 66633, "name": "Creator X"}],
        "credits": {"cast": [{"id": 1, "name": "latest season only", "order": 0}]},
        "aggregate_credits": {
            "cast": [{"id": 17419, "name": "Lead", "order": 0}],
            "crew": [{"id": 5, "name": "Ed", "jobs": [{"job": "Editor"}, {"job": "Foo"}]}],
        },
    })
    cat.finalize()
    t = cat.titles[(1396, "tv")]
    assert t.year == 2008 and t.runtime == 47 and t.keywords == ["drug dealer"]
    got = {(c.person_id, c.role) for c in cat.credits}
    assert got == {(17419, "actor"), (5, "editor"), (66633, "director")}


def test_adult_and_cast_depth():
    cat = Catalog()
    assert not add_payload(cat, "movie", {"id": 1, "adult": True})
    add_payload(cat, "movie", {
        "id": 2, "title": "Big cast",
        "credits": {"cast": [{"id": 100 + i, "name": "x", "order": i} for i in range(40)]},
    }, cast_depth=10)
    cat.finalize()
    assert len([c for c in cat.credits if c.role == "actor"]) == 10


def test_duplicate_credits_collapse():
    cat = Catalog()
    add_payload(cat, "movie", {"id": 3, "title": "t", "credits": {
        "cast": [{"id": 7, "name": "a", "order": 4}, {"id": 7, "name": "a", "order": 1}],
        "crew": [{"id": 8, "name": "w", "job": "Screenplay"},
                 {"id": 8, "name": "w", "job": "Story"}]}})
    cat.finalize()
    actor = [c for c in cat.credits if c.person_id == 7]
    assert len(actor) == 1 and actor[0].cast_order == 1
    assert len([c for c in cat.credits if c.person_id == 8]) == 1


def test_load_jsonl_formats(tmp_path):
    demo = tmp_path / "demo.jsonl.gz"
    with gzip.open(demo, "wt") as fh:
        fh.write(json.dumps({"medium": "movie", "payload": {"id": 10, "title": "D"},
                             "embedding_minilm": [0.1, 0.2, 0.3]}) + "\n")
    fetched = tmp_path / "fetched.jsonl"
    fetched.write_text(json.dumps({"media_type": "tv", "payload": {"id": 11, "name": "F"}})
                       + "\n" + json.dumps({"id": 12, "title": "bare"}) + "\n")
    cat = load_jsonl([demo, fetched])
    assert set(cat.titles) == {(10, "movie"), (11, "tv"), (12, "movie")}
    assert cat.titles[(10, "movie")].overview_vec.shape == (3,)


def test_merge_keeps_db_embeddings_and_adds_dump_credits():
    import numpy as np

    from cine_rec_person_dna.catalog import merge

    db = Catalog()
    add_payload(db, "movie", {"id": 1, "title": "x", "credits": {
        "cast": [{"id": 5, "name": "a", "order": 0}]}}, emb=[1.0, 0.0])
    dump = Catalog()
    add_payload(dump, "movie", {"id": 1, "title": "x", "credits": {
        "cast": [{"id": 5, "name": "a", "order": 0}, {"id": 6, "name": "b", "order": 9}]}})
    m = merge([db.finalize(), dump.finalize()])
    assert np.allclose(m.titles[(1, "movie")].overview_vec, [1.0, 0.0])
    assert {c.person_id for c in m.credits} == {5, 6} and len(m.credits) == 2


def test_runtime_and_budget_are_found_where_they_live():
    import asyncpg

    from cine_rec_person_dna.sources import _movie_column

    class Conn:  # tmdb_movies is a view without them; tmdb_media has runtime only
        async def fetch(self, sql):
            if "tmdb_movies" in sql or "budget" in sql:
                raise asyncpg.UndefinedColumnError("no such column")
            return []

    assert asyncio.run(_movie_column(Conn(), "runtime")) == "m.runtime"
    assert asyncio.run(_movie_column(Conn(), "budget")) == "NULL::bigint"
